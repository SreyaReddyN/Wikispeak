# pipeline/fetcher.py
# ─────────────────────────────────────────────────────────────
# Responsible for one thing: take a Wikipedia URL or title,
# return clean plain text ready for the summarizer.
#
# Why a dedicated module?
#   - The summarizer should never know where text came from.
#   - The fetcher should never know what happens to the text.
#   - Each piece does one job.  This is called separation of concerns.
# ─────────────────────────────────────────────────────────────

import re
import wikipedia                        # pip install wikipedia-api  ← note: package name differs
from urllib.parse import urlparse, unquote
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

# ── Return type ───────────────────────────────────────────────
# We use a dataclass instead of returning a raw string so callers
# always get structured data — title, text, and the canonical URL.
# Later, the database will store all three fields.
@dataclass
class FetchedArticle:
    title: str          # e.g. "Black hole"
    text: str           # full cleaned plain text
    url: str            # canonical Wikipedia URL
    word_count: int     # useful for logging and metrics


# ── Main public function ──────────────────────────────────────
def fetch_article(url: str) -> FetchedArticle:
    """
    Fetch a Wikipedia article from its URL.

    Args:
        url: A Wikipedia URL, e.g.
             https://en.wikipedia.org/wiki/Black_hole

    Returns:
        FetchedArticle with title, cleaned text, url, word_count

    Raises:
        ValueError:  if the URL is not a valid Wikipedia article URL
        ArticleNotFoundError: if Wikipedia can't find the article
        FetchError:  if any other network/API error occurs
    """
    # Step 1: extract the article title from the URL
    title = _extract_title_from_url(url)
    logger.info(f"Fetching Wikipedia article: '{title}'")

    # Step 2: fetch via the wikipedia library
    raw_text = _fetch_from_wikipedia(title)

    # Step 3: clean the raw text
    clean_text = _clean_text(raw_text)

    word_count = len(clean_text.split())
    logger.info(f"Fetched '{title}' — {word_count} words")

    return FetchedArticle(
        title=title,
        text=clean_text,
        url=url,
        word_count=word_count,
    )


# ── Step 1: URL → title ───────────────────────────────────────
def _extract_title_from_url(url: str) -> str:
    """
    Pull the article title out of a Wikipedia URL.

    https://en.wikipedia.org/wiki/Black_hole  →  "Black hole"
    https://en.wikipedia.org/wiki/Alan_Turing →  "Alan Turing"

    The title lives in the last segment of the URL path.
    Underscores are spaces in Wikipedia URLs.
    %XX percent-encoding (e.g. %27 = apostrophe) gets decoded.
    """
    parsed = urlparse(url)

    # Validate it's actually a Wikipedia URL
    if "wikipedia.org" not in parsed.netloc:
        raise ValueError(
            f"Not a Wikipedia URL: {url}\n"
            "Expected format: https://en.wikipedia.org/wiki/Article_Title"
        )

    # /wiki/Black_hole  →  ["", "wiki", "Black_hole"]
    path_parts = parsed.path.split("/")

    if len(path_parts) < 3 or path_parts[1] != "wiki":
        raise ValueError(
            f"Could not find article title in URL: {url}\n"
            "Expected format: https://en.wikipedia.org/wiki/Article_Title"
        )

    # "Black_hole" → "Black hole"
    raw_title = path_parts[2]
    title = unquote(raw_title).replace("_", " ")

    if not title:
        raise ValueError(f"Empty title extracted from URL: {url}")

    return title


# ── Step 2: fetch from Wikipedia API ─────────────────────────
def _fetch_from_wikipedia(title: str) -> str:
    """
    Use the wikipedia library to fetch article content.

    The wikipedia library handles:
      - Calling the Wikipedia API
      - Following redirects  (e.g. "AI" → "Artificial intelligence")
      - Raising DisambiguationError if the title is ambiguous

    We catch their exceptions and re-raise as our own so the rest
    of the app never needs to import the wikipedia library directly.
    """
    try:
        # auto_suggest=False means: use the exact title we provide,
        # don't let Wikipedia guess a different article.
        # This matters for programmatic use — we want predictable behaviour.
        page = wikipedia.page(title, auto_suggest=False)
        return page.content

    except wikipedia.exceptions.DisambiguationError as e:
        # e.options is a list of possible article titles
        options = e.options[:5]  # show first 5
        raise ArticleNotFoundError(
            f"'{title}' is ambiguous. Did you mean one of: {options}?\n"
            "Use the full article URL to be specific."
        ) from e

    except wikipedia.exceptions.PageError:
        raise ArticleNotFoundError(
            f"Wikipedia article not found: '{title}'\n"
            "Check the URL and try again."
        )

    except Exception as e:
        raise FetchError(
            f"Unexpected error fetching '{title}': {e}"
        ) from e


# ── Step 3: clean the text ────────────────────────────────────
def _clean_text(text: str) -> str:
    """
    Remove noise from raw Wikipedia article text.

    The wikipedia library returns mostly clean text, but there are
    still artefacts worth removing before we feed it to a model:

    1. Section headers like "== References ==" and "=== Notes ==="
       These are Wikipedia markup that survived extraction.

    2. Citation markers like [1], [2], [citation needed]
       They clutter the text and confuse the summarizer.

    3. Trailing whitespace and multiple blank lines
       The model doesn't care about formatting, so we normalise it.

    What we intentionally KEEP:
    - All actual sentence content
    - Paragraph breaks (double newline)
    - Numbers, dates, proper nouns
    """

    # Remove section headers:  == History ==  or  === Early life ===
    # re.MULTILINE makes ^ and $ match line boundaries, not just string boundaries
    text = re.sub(r"^={2,}\s*.+?\s*={2,}$", "", text, flags=re.MULTILINE)

    # Remove citation markers: [1]  [23]  [citation needed]  [note 1]
    text = re.sub(r"\[[\w\s]+\]", "", text)

    # Collapse 3+ consecutive newlines down to 2 (one paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from the whole text
    text = text.strip()

    return text


# ── Custom exceptions ─────────────────────────────────────────
# We define our own exception classes instead of raising generic
# Exception or ValueError everywhere.
#
# Why?  Because callers can catch them specifically:
#
#   try:
#       article = fetch_article(url)
#   except ArticleNotFoundError:
#       return 404 response
#   except FetchError:
#       return 503 response
#
# This is much cleaner than catching bare Exception everywhere.

class ArticleNotFoundError(Exception):
    """Raised when Wikipedia cannot find the requested article."""
    pass

class FetchError(Exception):
    """Raised when a network or API error occurs during fetching."""
    pass


# ── Quick manual test ─────────────────────────────────────────
# This block only runs when you execute this file directly:
#   python3 pipeline/fetcher.py
#
# It does NOT run when another file imports from this module.
# This is the  if __name__ == "__main__"  pattern — every Python
# file can have its own built-in test this way.

if __name__ == "__main__":
    import sys

    # Allow passing a URL as a command-line argument, or use default
    test_url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://en.wikipedia.org/wiki/Black_hole"

    print(f"\nFetching: {test_url}\n")

    try:
        article = fetch_article(test_url)
        print(f"Title:      {article.title}")
        print(f"Word count: {article.word_count}")
        print(f"URL:        {article.url}")
        print(f"\nFirst 500 characters of cleaned text:")
        print("─" * 50)
        print(article.text[:500])
        print("─" * 50)
    except (ArticleNotFoundError, FetchError, ValueError) as e:
        print(f"Error: {e}")