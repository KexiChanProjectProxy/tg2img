import asyncio
import logging
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx
from telegram import Update, InputMediaPhoto
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.error import RetryAfter, TimedOut

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.environ["BOT_TOKEN"]
TELEGRAPH_API = "https://api.telegra.ph/getPage/{path}?return_content=true"
TELEGRAPH_BASE = "https://telegra.ph"
MEDIA_GROUP_MAX = 10


def parse_telegraph_url(text: str) -> str | None:
    """Extract the path portion from a Telegraph URL."""
    match = re.search(r"https?://(?:te\.legra\.ph|telegra\.ph)/(.+)", text)
    if match:
        path = match.group(1).strip()
        # Strip query string or fragment if present
        path = re.split(r"[?#]", path)[0].rstrip("/")
        return path if path else None
    return None


async def fetch_page(path: str) -> dict:
    """Fetch a Telegraph page and return its content object."""
    url = TELEGRAPH_API.format(path=path)
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(url)
        response.raise_for_status()
        data = response.json()
    if not data.get("ok"):
        raise ValueError(f"Telegraph API error: {data.get('error', 'Unknown error')}")
    return data["result"]


def extract_image_urls(content) -> list[str]:
    """Recursively walk Telegraph node tree and collect image URLs."""
    seen = {}
    order = []

    def _walk(node):
        if isinstance(node, dict):
            if node.get("tag") == "img":
                attrs = node.get("attrs") or {}
                src = attrs.get("src")
                if src:
                    if src.startswith("/"):
                        src = TELEGRAPH_BASE + src
                    if src not in seen:
                        seen[src] = True
                        order.append(src)
            for child in node.get("children") or []:
                _walk(child)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(content)
    return order


async def download_images(urls: list[str], dest_dir: str) -> list[Path]:
    """Download images concurrently, saving as 001.jpg, 002.jpg, etc."""
    dest = Path(dest_dir)
    semaphore = asyncio.Semaphore(5)
    results: list[Path | None] = [None] * len(urls)

    async def _download(index: int, url: str) -> None:
        async with semaphore:
            filename = dest / f"{index + 1:03d}.jpg"
            try:
                async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
                    response = await client.get(url)
                    response.raise_for_status()
                    filename.write_bytes(response.content)
                    results[index] = filename
            except Exception as exc:
                logger.warning("Failed to download %s: %s", url, exc)

    await asyncio.gather(*(_download(i, u) for i, u in enumerate(urls)))
    return [p for p in results if p is not None]


async def reencode_image(input_path: Path, output_path: Path) -> bool:
    """Re-encode a single image using ffmpeg. Returns True on success."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-i", str(input_path),
            "-q:v", "2",
            str(output_path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        return proc.returncode == 0
    except FileNotFoundError:
        raise
    except Exception as exc:
        logger.warning("ffmpeg failed for %s: %s", input_path, exc)
        return False


async def reencode_all(paths: list[Path], out_dir: Path) -> list[Path]:
    """Re-encode all images with limited concurrency. Falls back to raw on failure."""
    semaphore = asyncio.Semaphore(4)
    output_paths: list[Path | None] = [None] * len(paths)

    async def _reencode(index: int, src: Path) -> None:
        async with semaphore:
            dest = out_dir / f"{index + 1:03d}.jpg"
            try:
                success = await reencode_image(src, dest)
                if success and dest.exists():
                    output_paths[index] = dest
                else:
                    logger.warning("ffmpeg produced no output for %s, using raw", src)
                    shutil.copy2(src, dest)
                    output_paths[index] = dest
            except FileNotFoundError:
                raise
            except Exception as exc:
                logger.warning("Re-encode error for %s: %s, using raw", src, exc)
                shutil.copy2(src, dest)
                output_paths[index] = dest

    await asyncio.gather(*(_reencode(i, p) for i, p in enumerate(paths)))
    return [p for p in output_paths if p is not None]


def smart_chunk(lst: list, max_size: int = 10) -> list[list]:
    """Chunk a list so every chunk has 2–10 items, with special handling."""
    if not lst:
        return []
    if len(lst) == 1:
        return [[lst[0]]]

    chunks = []
    remaining = list(lst)
    while len(remaining) > max_size:
        chunks.append(remaining[:max_size])
        remaining = remaining[max_size:]

    # remaining has 1..max_size items
    if not remaining:
        pass
    elif len(remaining) == 1 and chunks:
        # Last chunk would be size 1: steal one from previous chunk
        last_chunk = chunks[-1]
        stolen = last_chunk[-1]
        chunks[-1] = last_chunk[:-1]
        chunks.append([stolen, remaining[0]])
    else:
        chunks.append(remaining)

    return chunks


async def retry_on_flood(coro_func, *args, max_retries: int = 3, **kwargs):
    """Call coro_func(*args, **kwargs), retrying on Telegram flood-control or timeout errors."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_func(*args, **kwargs)
        except RetryAfter as exc:
            if attempt >= max_retries:
                raise
            wait = exc.retry_after
            logger.warning("Flood control: waiting %s seconds (attempt %d)", wait, attempt + 1)
            await asyncio.sleep(wait)
        except TimedOut:
            if attempt >= max_retries:
                raise
            wait = 2 ** attempt
            logger.warning("Request timed out, retrying in %s seconds (attempt %d)", wait, attempt + 1)
            await asyncio.sleep(wait)


async def send_media_groups(bot, chat_id: int, paths: list[Path], title: str) -> None:
    """Send images as Telegram media groups (or single photo)."""
    caption = f"\U0001f4f0 {title}\n{len(paths)} image(s)"

    if len(paths) == 1:
        with open(paths[0], "rb") as f:
            await retry_on_flood(bot.send_photo, chat_id=chat_id, photo=f, caption=caption)
        return

    chunks = smart_chunk(paths, max_size=MEDIA_GROUP_MAX)
    for chunk_index, chunk in enumerate(chunks):
        media = []
        for photo_index, path in enumerate(chunk):
            photo_caption = caption if (chunk_index == 0 and photo_index == 0) else None
            with open(path, "rb") as f:
                media.append(InputMediaPhoto(media=f.read(), caption=photo_caption))

        await retry_on_flood(bot.send_media_group, chat_id=chat_id, media=media)

        if chunk_index < len(chunks) - 1:
            await asyncio.sleep(1)


def create_zip(paths: list[Path], zip_path: Path, title: str) -> Path:
    """Create a ZIP archive of the given files."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            zf.write(path, arcname=path.name)
    return zip_path


async def send_zip(bot, chat_id: int, zip_path: Path, title: str) -> None:
    """Send the ZIP archive as a document, or notify if it's too large."""
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    if size_mb > 50:
        await bot.send_message(
            chat_id=chat_id,
            text=(
                f"The ZIP archive for '{title}' is {size_mb:.1f} MB, which exceeds "
                "Telegram's 50 MB file limit and cannot be sent."
            ),
        )
        return

    with open(zip_path, "rb") as f:
        await retry_on_flood(
            bot.send_document,
            chat_id=chat_id,
            document=f,
            filename=f"{title[:50]}.zip",
            caption=f"\U0001f4e6 {title} — ZIP archive",
        )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    await update.message.reply_text(
        "Welcome to the Telegraph-to-Image bot!\n\n"
        "Send me a link to any Telegraph article (telegra.ph) and I will:\n"
        "  1. Extract all images from the article\n"
        "  2. Re-encode them for quality\n"
        "  3. Send them as a photo album\n"
        "  4. Send a ZIP archive of all images\n\n"
        "Just paste a telegra.ph URL and I'll handle the rest."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text messages containing Telegraph URLs."""
    text = update.message.text or ""
    path = parse_telegraph_url(text)

    if not path:
        await update.message.reply_text(
            "Please send a valid Telegraph URL.\n"
            "Example: https://telegra.ph/My-Article-01-01"
        )
        return

    status_msg = await update.message.reply_text("Fetching article...")
    tmp_dir = tempfile.mkdtemp(prefix="tg2img_")

    try:
        # Fetch page
        try:
            page = await fetch_page(path)
        except Exception as exc:
            logger.error("Failed to fetch Telegraph page '%s': %s", path, exc)
            await status_msg.edit_text(f"Failed to fetch the article: {exc}")
            return

        title = page.get("title") or path

        # Extract images
        await status_msg.edit_text("Extracting images...")
        content = page.get("content") or []
        image_urls = extract_image_urls(content)

        if not image_urls:
            await status_msg.edit_text("No images found in this article.")
            return

        # Download images
        n_images = len(image_urls)
        await status_msg.edit_text(f"Downloading {n_images} image(s)...")
        download_dir = os.path.join(tmp_dir, "downloaded")
        os.makedirs(download_dir, exist_ok=True)
        downloaded = await download_images(image_urls, download_dir)

        if not downloaded:
            await status_msg.edit_text("Could not download any images.")
            return

        # Re-encode images
        n_downloaded = len(downloaded)
        await status_msg.edit_text(f"Re-encoding {n_downloaded} image(s)...")
        encode_dir = Path(tmp_dir) / "encoded"
        encode_dir.mkdir(exist_ok=True)

        ffmpeg_unavailable = False
        try:
            encoded = await reencode_all(downloaded, encode_dir)
        except FileNotFoundError:
            ffmpeg_unavailable = True
            logger.warning("ffmpeg not found, using raw downloaded files")
            await status_msg.edit_text(
                "ffmpeg is not installed on this server. Sending raw downloaded images..."
            )
            encoded = downloaded

        if not encoded:
            await status_msg.edit_text("Re-encoding produced no usable files.")
            return

        # Send media groups
        if not ffmpeg_unavailable:
            await status_msg.edit_text("Sending images...")
        await send_media_groups(context.bot, update.effective_chat.id, encoded, title)

        # Create and send ZIP
        await status_msg.edit_text("Creating ZIP archive...")
        zip_path = Path(tmp_dir) / "images.zip"
        create_zip(encoded, zip_path, title)

        await status_msg.edit_text("Sending ZIP archive...")
        await send_zip(context.bot, update.effective_chat.id, zip_path, title)

        await status_msg.edit_text("Done! \u2713")

    except Exception as exc:
        logger.exception("Unexpected error handling message")
        try:
            await status_msg.edit_text(f"An unexpected error occurred: {exc}")
        except Exception:
            pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()
