"""Text cleaning. Identical to Section 1.3 of the Colab notebook, so both produce the same splits."""
import html
import re

SPECIAL_CODES = {39: "'", 36: "$", 151: " - ", 150: "-", 145: "'", 146: "'", 147: '"', 148: '"', 38: "&"}
TAG_RE = re.compile(r"<[^>]+>")
BARE_ENTITY_RE = re.compile(r"&?\b(quot|amp|hellip|nbsp|rsquo|lsquo|rdquo|ldquo|mdash|ndash|lt|gt);")   # "quot;" without the "&"


def clean_text(s):
    """Remove the HTML leftovers found in AG News (#39;, quot;, &lt;b&gt;, backslashes)."""
    s = "" if s is None or s != s else str(s)          # s != s is True only for NaN
    s = html.unescape(s)                                  # &lt;b&gt; -> <b>, &amp; -> &
    s = re.sub(r"\s#39;", "'", s)                         # "Street #39;s" -> "Street's"
    s = re.sub(r"#(\d+);", lambda m: SPECIAL_CODES.get(int(m.group(1)), " "), s)   # #36; -> $
    s = BARE_ENTITY_RE.sub(lambda m: html.unescape(f"&{m.group(1)};"), s)        # quot; -> ", hellip; -> …
    s = TAG_RE.sub(" ", s)                                # remove HTML tags
    s = s.replace("\\", " ")
    return re.sub(r"\s+", " ", s).strip()


def build_text(title, description):
    """Join title and description into the single text field every model uses."""
    title, description = clean_text(title), clean_text(description)
    if title and title[-1] not in ".!?":
        title += "."
    return f"{title} {description}".strip()


def normalize(text):
    """Lower-case, letters and digits only. Used to find duplicates and train/test overlap."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def ft_tokenize(s):
    """fastText splits on spaces only, so lower-case and separate punctuation first."""
    s = s.lower()
    s = re.sub(r"([.,!?;:()\"'$%&/\-])", r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()
