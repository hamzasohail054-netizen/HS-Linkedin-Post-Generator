"""LinkedIn Post Generator: write with Groq, publish with LinkedIn's official API."""

import hashlib
import hmac
import io
import json
import os
import re
import secrets as token_lib
import struct
import threading
import time
from urllib.parse import quote, urlencode

import requests
import streamlit as st
from PIL import Image
from pypdf import PdfReader

# ---------------------------------------------------------------- settings
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
REST_URL = "https://api.linkedin.com/rest"
DEFAULT_LINKEDIN_VERSION = "202610"
SCOPES = "openid profile w_member_social"

MAX_CHARS = 3000
MAX_BOLD = 5
TIMEOUT = 60
UPLOAD_TIMEOUT = 600

MB = 1024 * 1024
MAX_IMAGE_PIXELS = 36_152_320
MAX_GIF_FRAMES = 250
MAX_IMAGE_BYTES = 20 * MB  # app's own safety cap
MAX_VIDEO_BYTES = 200 * MB  # Streamlit's default upload limit
MIN_VIDEO_BYTES = 75 * 1024
MAX_PDF_BYTES = 100 * MB
MAX_PDF_PAGES = 300

TONES = {
    "Professional": "Clear and insightful. Little or no emoji.",
    "Casual": "Friendly, simple words, a few emojis.",
    "Storytelling": "Structure: hook, situation, challenge, lesson.",
    "Professional Storytelling": (
        "Structure: hook, situation, challenge, lesson, in a polished business voice. "
        "Little or no emoji. End with a professional takeaway."
    ),
}
GOALS = ["Educate", "Start a discussion", "Share an achievement", "Promote something"]
LENGTHS = {"Short (~500)": 500, "Medium (~1,200)": 1200, "Long (~2,200)": 2200}
LANGUAGES = ["English", "Urdu", "Roman Urdu"]

SECRET_NAMES = [
    "GROQ_API_KEY",
    "LINKEDIN_CLIENT_ID",
    "LINKEDIN_CLIENT_SECRET",
    "LINKEDIN_REDIRECT_URI",
    "APP_PASSWORD",
]


class AppError(Exception):
    """An error whose message is safe to show to the user."""


class UnknownOutcome(AppError):
    """The publish request was sent, but we do not know whether LinkedIn accepted it."""


# ---------------------------------------------------------------- secrets
def clean_secret(value):
    """Keep printable ASCII only, so HTTP headers never fail on invisible characters."""
    return "".join(ch for ch in str(value or "") if 32 <= ord(ch) < 127).strip()


def get_secret(name, default=""):
    try:
        value = st.secrets[name]
    except Exception:  # no secrets file, or the key is not in it
        value = os.environ.get(name, default)
    return clean_secret(value)


# ---------------------------------------------------------------- text handling
def _bold_char(ch):
    if "A" <= ch <= "Z":
        return chr(0x1D5D4 + ord(ch) - ord("A"))
    if "a" <= ch <= "z":
        return chr(0x1D5EE + ord(ch) - ord("a"))
    if "0" <= ch <= "9":
        return chr(0x1D7EC + ord(ch) - ord("0"))
    return ch


def _bold_phrase(phrase):
    """Bold Latin letters and digits, but never hashtags, mentions or links."""
    parts = re.split(r"(\s+)", phrase)
    skip = re.compile(r"^\W*(#|@|https?://|www\.)", re.IGNORECASE)
    return "".join(p if skip.match(p) else "".join(map(_bold_char, p)) for p in parts)


def format_post(draft, bold_on=True):
    """Turn the editable draft into exactly what will be published."""
    text = draft.replace("\r\n", "\n")
    text = re.sub(r"(?m)^\s{0,3}#{1,6}[ \t]+", "", text)  # markdown headings
    text = re.sub(r"(?m)^[ \t]*[*-][ \t]+", "• ", text)  # markdown bullets
    used = 0

    def replace(match):
        nonlocal used
        used += 1
        return _bold_phrase(match.group(1)) if bold_on and used <= MAX_BOLD else match.group(1)

    text = re.sub(r"\*\*([^*\n]+?)\*\*", replace, text)
    text = text.replace("**", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def post_length(text):
    """UTF-16 units: Unicode bold letters and most emojis count as 2."""
    return len(text.encode("utf-16-le")) // 2


def escape_commentary(text):
    """Escape LinkedIn 'little text format' characters while keeping #hashtags."""
    reserved = re.compile(r"([\\|{}@\[\]()<>#*_~])")
    pieces = re.split(r"((?<![\w#])#\w+)", text)
    return "".join(
        piece if i % 2 else reserved.sub(r"\\\1", piece) for i, piece in enumerate(pieces)
    )


def clean_hashtags(tags, limit):
    result, seen = [], set()
    for tag in tags:
        word = re.sub(r"\W", "", str(tag))
        if word and not word.isdigit() and word.lower() not in seen:
            seen.add(word.lower())
            result.append("#" + word)
    return result[:limit]


def compose(hook, body, hashtags, link=""):
    return "\n\n".join(p.strip() for p in (hook, body, link, " ".join(hashtags)) if p.strip())


def fit_to_limit(hook, body, hashtags, link="", bold_on=True):
    """Cut the body at a full sentence until the post fits. Hashtags are kept."""

    def too_long(candidate):
        return post_length(format_post(compose(hook, candidate, hashtags, link), bold_on)) > MAX_CHARS

    if not too_long(body):
        return compose(hook, body, hashtags, link)
    ends = [m.end() for m in re.finditer(r"[.!?۔؟](?=\s|$|\*)", body)]
    for end in reversed(ends):
        candidate = body[:end]
        if candidate.count("**") % 2:
            candidate += "**"
        if not too_long(candidate):
            return compose(hook, candidate, hashtags, link)
    candidate = body
    while candidate and too_long(candidate):
        candidate = candidate[:-50]
    return compose(hook, candidate, hashtags, link)


# ---------------------------------------------------------------- Groq
def build_prompt(o):
    return f"""Write a LinkedIn post. Return ONLY a JSON object with these keys:
"hooks": 3 different opening options, each 1 to 3 short lines and under 200 characters
"body": the rest of the post, without any hook or hashtags
"hashtags": exactly {o['hashtag_count']} relevant hashtags in Latin letters, mixing broad and niche
"visual_suggestion": one or two sentences on an image, video or PDF carousel to attach
"missing_details": a list of facts you need from the author. Leave it empty unless the post
cannot be written truthfully without them.

Topic: {o['topic']}
Target audience: {o['audience'] or 'general professional audience'}
Goal: {o['goal']}
Language: {o['language']}
Tone: {o['tone']}. {TONES[o['tone']]}
Target length of the whole post: about {o['length']} characters.
Key points from the author: {o['key_points'] or 'none'}

Rules:
- Each hook uses a bold claim, contrarian insight, specific number or relatable problem.
- Every hook must lead naturally into the same body.
- One core takeaway with concrete specifics (frameworks, steps, mistakes to avoid).
- Paragraphs of 1 to 3 sentences. Use • or → for lists.
- End the body with a short conclusion and one easy, open-ended question.
- Natural human voice. No clickbait, cliches, filler, engagement bait or links.
- Never invent facts, statistics or personal experiences. Use numbers and first-person
  experiences only if they appear in the key points. Never claim a hashtag is trending.
- Mark 3 to 5 short key phrases as **like this**. Use no other markdown."""


def groq_chat(api_key, model, messages):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_completion_tokens": 3000,
        "response_format": {"type": "json_object"},
    }
    if model.startswith("openai/gpt-oss"):
        payload.update(reasoning_effort="low", include_reasoning=False)
    else:
        payload.update(reasoning_effort="none")
    for attempt in range(3):
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=TIMEOUT,
            )
        except requests.RequestException as error:
            raise AppError(f"Could not reach Groq: {error}") from error
        if response.status_code == 429:
            try:
                wait = float(response.headers.get("retry-after", 5))
            except ValueError:
                wait = 5
            if attempt < 2 and wait <= 30:
                time.sleep(wait)
                continue
            raise AppError(f"Groq rate limit reached. Try again in about {int(wait)} seconds.")
        if response.status_code != 200:
            raise AppError(f"Groq error {response.status_code}: {response.text}")
        try:
            content = response.json()["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError) as error:
            raise AppError("Groq returned an unreadable response.") from error
        if content.strip():
            return content
    raise AppError("Groq returned an empty response. Try again or pick another model.")


def parse_reply(content):
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0))
        no_links = re.compile(r"(https?://|www\.)\S+")
        hooks = [no_links.sub("", str(h)).strip() for h in data["hooks"] if str(h).strip()][:3]
        body = no_links.sub("", str(data["body"])).strip()
        if not hooks or not body:
            raise ValueError("empty post")
        return {
            "hooks": hooks,
            "body": body,
            "hashtags": list(data.get("hashtags") or []),
            "visual": str(data.get("visual_suggestion") or ""),
            "missing": [str(m) for m in (data.get("missing_details") or []) if str(m).strip()],
        }
    except (AttributeError, ValueError, KeyError, TypeError) as error:
        raise AppError("The model returned an unexpected format. Please generate again.") from error


def generate_post(api_key, model, options):
    messages = [
        {"role": "system", "content": "You are an expert, honest LinkedIn copywriter."},
        {"role": "user", "content": build_prompt(options)},
    ]
    bold_on, link = options["bold_on"], options["link_in_post"]
    for attempt in range(3):  # first try plus 2 shortening retries
        content = groq_chat(api_key, model, messages)
        post = parse_reply(content)
        post["hashtags"] = clean_hashtags(post["hashtags"], options["hashtag_count"])
        longest = max(post["hooks"], key=lambda h: post_length(format_post(h, bold_on)))
        full = compose(longest, post["body"], post["hashtags"], link)
        if post_length(format_post(full, bold_on)) <= MAX_CHARS:
            return post
        if attempt < 2:
            messages += [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Too long. Shorten the body a lot. Same JSON format."},
            ]
    fitted = fit_to_limit(longest, post["body"], post["hashtags"], link, bold_on)
    body = fitted[len(longest.strip()):].strip()
    for tail in (" ".join(post["hashtags"]), link.strip()):
        if tail and body.endswith(tail):
            body = body[: -len(tail)].strip()
    post["body"] = body
    return post


# ---------------------------------------------------------------- LinkedIn login
def make_state(client_secret):
    base = f"{int(time.time())}.{token_lib.token_urlsafe(12)}"
    signature = hmac.new(client_secret.encode(), base.encode(), hashlib.sha256).hexdigest()
    return f"{base}.{signature}"


def check_state(state, client_secret, max_age=600):
    """Signed and time-limited, so it still verifies after the redirect."""
    try:
        issued, nonce, signature = state.split(".")
        base = f"{issued}.{nonce}"
        expected = hmac.new(client_secret.encode(), base.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(signature, expected) and time.time() - int(issued) <= max_age
    except (ValueError, TypeError, AttributeError):
        return False


def login_url(client_id, client_secret, redirect_uri):
    query = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": make_state(client_secret),
        "scope": SCOPES,
    }
    return f"{AUTH_URL}?{urlencode(query, quote_via=quote)}"


def connect_account(code, client_id, client_secret, redirect_uri):
    try:
        response = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
            },
            timeout=TIMEOUT,
        )
        if response.status_code != 200:
            raise AppError(f"LinkedIn login failed ({response.status_code}): {response.text}")
        token = clean_secret(response.json()["access_token"])
        info = requests.get(USERINFO_URL, headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
        if info.status_code != 200:
            raise AppError(f"Could not read your profile ({info.status_code}): {info.text}")
        data = info.json()
        return {"token": token, "author": f"urn:li:person:{data['sub']}", "name": data.get("name", "you")}
    except (requests.RequestException, ValueError, KeyError) as error:
        raise AppError(f"LinkedIn login failed: {error}") from error


# ---------------------------------------------------------------- attachments
def mp4_duration(data):
    """Read the duration in seconds from the MP4 'mvhd' box, or None."""
    position = data.find(b"mvhd")
    if position < 0:
        return None
    try:
        if data[position + 4] == 1:
            scale, duration = struct.unpack(">IQ", data[position + 24 : position + 36])
        else:
            scale, duration = struct.unpack(">II", data[position + 16 : position + 24])
        return duration / scale if scale else None
    except (struct.error, IndexError):
        return None


def check_attachment(filename, data):
    """Return the attachment kind, or raise AppError explaining the problem."""
    extension = filename.lower().rsplit(".", 1)[-1]
    if extension in ("jpg", "jpeg", "png", "gif"):
        if len(data) > MAX_IMAGE_BYTES:
            raise AppError("Image is larger than 20 MB.")
        try:
            image = Image.open(io.BytesIO(data))
            width, height = image.size
            frames = getattr(image, "n_frames", 1)
            real_format = image.format
        except Exception as error:
            raise AppError("This file is not a readable image.") from error
        if real_format not in ("JPEG", "PNG", "GIF", "MPO"):
            raise AppError("LinkedIn accepts JPG, PNG and GIF images only.")
        if width * height > MAX_IMAGE_PIXELS:
            raise AppError("Image has too many pixels (limit 36,152,320).")
        if frames > MAX_GIF_FRAMES and real_format == "GIF":
            raise AppError("GIF has more than 250 frames.")
        return "image"
    if extension == "mp4":
        if not MIN_VIDEO_BYTES <= len(data) <= MAX_VIDEO_BYTES:
            raise AppError("Video must be between 75 KB and 200 MB.")
        if data[4:8] != b"ftyp":
            raise AppError("This file is not a valid MP4 video.")
        seconds = mp4_duration(data)
        if seconds is not None and not 3 <= seconds <= 1800:
            raise AppError("Video must be between 3 seconds and 30 minutes.")
        return "video"
    if extension == "pdf":
        if len(data) > MAX_PDF_BYTES:
            raise AppError("PDF is larger than 100 MB.")
        try:
            pages = len(PdfReader(io.BytesIO(data)).pages)
        except Exception as error:
            raise AppError("This PDF cannot be read (is it password protected?).") from error
        if pages > MAX_PDF_PAGES:
            raise AppError("PDF has more than 300 pages.")
        return "document"
    raise AppError("Unsupported file type.")


# ---------------------------------------------------------------- LinkedIn publishing
def rest_headers(token, version):
    return {
        "Authorization": f"Bearer {token}",
        "Linkedin-Version": version,
        "X-Restli-Protocol-Version": "2.0.0",
    }


def api_error(step, response):
    hint = ""
    if response.status_code == 401:
        hint = " Your login has expired: connect LinkedIn again."
    elif response.status_code == 403:
        hint = " Your app or scopes may not allow this: check the Products tab."
    return AppError(f"{step} failed ({response.status_code}): {response.text}{hint}")


def initialize_upload(kind, account, version, extra=None):
    response = requests.post(
        f"{REST_URL}/{kind}s?action=initializeUpload",
        headers=rest_headers(account["token"], version),
        json={"initializeUploadRequest": {"owner": account["author"], **(extra or {})}},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise api_error(f"Starting the {kind} upload", response)
    return response.json()["value"]


def put_bytes(url, token, data):
    response = requests.put(
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
        data=data,
        timeout=UPLOAD_TIMEOUT,
    )
    if response.status_code not in (200, 201):
        raise api_error("Uploading the file", response)
    return response


def wait_until_ready(kind, urn, account, version, tries=60):
    """Poll the status. A w_member_social token may not be allowed to, so then just pause."""
    for _ in range(tries):
        response = requests.get(
            f"{REST_URL}/{kind}s/{quote(urn, safe='')}",
            headers=rest_headers(account["token"], version),
            timeout=TIMEOUT,
        )
        if response.status_code != 200:
            time.sleep(8)
            return
        status = response.json().get("status")
        if status == "AVAILABLE":
            return
        if status == "PROCESSING_FAILED":
            raise AppError(f"LinkedIn could not process the {kind}.")
        time.sleep(5)


def upload_attachment(attachment, account, version):
    kind, data = attachment["kind"], attachment["data"]
    if kind == "video":
        value = initialize_upload(
            kind,
            account,
            version,
            {"fileSizeBytes": len(data), "uploadCaptions": False, "uploadThumbnail": False},
        )
        parts = []
        for part in value["uploadInstructions"]:
            chunk = data[part["firstByte"] : part["lastByte"] + 1]
            parts.append(put_bytes(part["uploadUrl"], account["token"], chunk).headers["ETag"].strip('"'))
        urn = value["video"]
        response = requests.post(
            f"{REST_URL}/videos?action=finalizeUpload",
            headers=rest_headers(account["token"], version),
            json={
                "finalizeUploadRequest": {
                    "video": urn,
                    "uploadToken": value.get("uploadToken", ""),
                    "uploadedPartIds": parts,
                }
            },
            timeout=TIMEOUT,
        )
        if response.status_code not in (200, 201):
            raise api_error("Finishing the video upload", response)
    else:
        value = initialize_upload(kind, account, version)
        put_bytes(value["uploadUrl"], account["token"], data)
        urn = value[kind]
    wait_until_ready(kind, urn, account, version)
    media = {"id": urn}
    if kind == "image":
        media["altText"] = attachment["label"]
    else:
        media["title"] = attachment["label"]
    return media


def publish_post(text, account, version, attachment=None):
    """Publish and return the post URL."""
    try:
        media = upload_attachment(attachment, account, version) if attachment else None
    except (requests.RequestException, KeyError, ValueError) as error:
        raise AppError(f"Attachment upload failed, nothing was posted: {error}") from error

    body = {
        "author": account["author"],
        "commentary": escape_commentary(text),
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    if media:
        body["content"] = {"media": media}

    for attempt in range(4):
        try:
            response = requests.post(
                f"{REST_URL}/posts",
                headers=rest_headers(account["token"], version),
                json=body,
                timeout=TIMEOUT,
            )
        except requests.RequestException as error:
            raise UnknownOutcome(
                f"The connection dropped while publishing ({error}). Check your profile before retrying."
            ) from error
        if response.status_code == 201:
            urn = response.headers.get("x-restli-id", "")
            return f"https://www.linkedin.com/feed/update/{urn}/"
        still_processing = media and response.status_code in (400, 422) and re.search(
            r"processing|not (yet )?(ready|available)", response.text, re.IGNORECASE
        )
        if still_processing and attempt < 3:
            time.sleep(10)
            continue
        if response.status_code >= 500:
            raise UnknownOutcome(
                f"LinkedIn server error {response.status_code}: {response.text}. "
                "Check your profile before retrying."
            )
        raise api_error("Publishing", response)


# ---------------------------------------------------------------- duplicate protection
@st.cache_resource
def publish_registry():
    """Shared by all sessions while the app process is running."""
    return {"lock": threading.Lock(), "done": set()}


def post_fingerprint(text, attachment):
    digest = hashlib.sha256(text.encode())
    if attachment:
        digest.update(hashlib.sha256(attachment["data"]).digest())
    return digest.hexdigest()


def publish_once(text, account, version, attachment=None):
    registry = publish_registry()
    key = account["author"] + post_fingerprint(text, attachment)
    with registry["lock"]:
        if key in registry["done"]:
            raise AppError("This exact post was already published (or is being published).")
        registry["done"].add(key)
    try:
        return publish_post(text, account, version, attachment)
    except UnknownOutcome:
        raise  # keep it blocked: it may be live
    except BaseException:
        with registry["lock"]:
            registry["done"].discard(key)
        raise


# ---------------------------------------------------------------- UI
def password_gate(password):
    if st.session_state.get("unlocked"):
        return
    if not password:
        st.warning("Developer setup needed: add the secret APP_PASSWORD. The app stays locked.")
        st.stop()
    with st.form("login"):
        entered = st.text_input("App password", type="password")
        if st.form_submit_button("Unlock"):
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state.unlocked = True
                st.rerun()
            time.sleep(2)  # slows down guessing
            st.error("Wrong password.")
    st.stop()


def linkedin_panel(keys):
    needed = ["LINKEDIN_CLIENT_ID", "LINKEDIN_CLIENT_SECRET", "LINKEDIN_REDIRECT_URI"]
    ready = all(keys[n] for n in needed)
    client_id, client_secret, redirect_uri = (keys[n] for n in needed)
    pending = st.session_state.pop("oauth_code", None)
    if pending and ready:
        code, state = pending
        if not check_state(state, client_secret):
            st.sidebar.error("Login link expired or invalid. Please connect again.")
        else:
            try:
                st.session_state.account = connect_account(code, client_id, client_secret, redirect_uri)
            except AppError as error:
                st.sidebar.error(str(error))
    st.sidebar.header("LinkedIn")
    account = st.session_state.get("account")
    if account:
        st.sidebar.success(f"Connected as {account['name']}")
        if st.sidebar.button("Disconnect"):
            del st.session_state["account"]
            st.rerun()
    elif ready:
        st.sidebar.link_button("Connect LinkedIn", login_url(client_id, client_secret, redirect_uri))
        st.sidebar.caption("Login opens a new tab. Continue there.")
    else:
        st.sidebar.warning("Publishing is off until the LinkedIn secrets are added.")
    return account


def change_hook():
    """Swap the opening lines, but never overwrite an opening the user edited."""
    new, old = st.session_state.hook_choice, st.session_state.active_hook
    draft = st.session_state.draft
    if draft.startswith(old):
        st.session_state.draft = new + draft[len(old):]
        st.session_state.active_hook = new
    else:
        st.session_state.hook_note = "You edited the opening, so it was not replaced."


def do_publish(text, account, version, attachment):
    try:
        with st.spinner("Publishing to LinkedIn..."):
            st.session_state.result = ("ok", publish_once(text, account, version, attachment))
    except AppError as error:
        st.session_state.result = ("error", str(error))


def main():
    st.set_page_config(page_title="LinkedIn Post Generator", page_icon="✍️")

    # Keep the login code safe while the password screen is shown.
    if "code" in st.query_params:
        st.session_state.oauth_code = (st.query_params["code"], st.query_params.get("state", ""))
        st.query_params.clear()
    elif "error" in st.query_params:
        st.error(f"LinkedIn login: {st.query_params.get('error_description', st.query_params['error'])}")
        st.query_params.clear()

    keys = {name: get_secret(name) for name in SECRET_NAMES}
    version = get_secret("LINKEDIN_VERSION") or DEFAULT_LINKEDIN_VERSION

    st.title("LinkedIn Post Generator")
    password_gate(keys["APP_PASSWORD"])

    missing = [name for name in SECRET_NAMES if not keys[name]]
    if missing:
        st.warning("Developer setup needed. Missing secrets: " + ", ".join(missing))
    account = linkedin_panel(keys)
    model = st.sidebar.selectbox("Groq model", GROQ_MODELS)
    auto_publish = st.sidebar.toggle("Auto-publish after generating", value=False)
    if auto_publish:
        st.sidebar.caption("Posts go live without your review.")

    # ---- inputs
    topic = st.text_input("Topic *")
    left, right = st.columns(2)
    tone = left.selectbox("Tone", list(TONES))
    goal = right.selectbox("Goal", GOALS)
    length_name = left.selectbox("Length", list(LENGTHS), index=1)
    language = right.selectbox("Language", LANGUAGES)
    audience = st.text_input("Target audience (optional)")
    key_points = st.text_area("Key points and facts (optional)")
    hashtag_count = left.slider("Hashtags", 3, 10, 6)
    bold_on = right.toggle("Bold key phrases", value=True)

    link = st.text_input("Link (optional)")
    link_place = st.radio("Where should the link go?", ["Comment (I will paste it)", "End of post"], horizontal=True)
    link_in_post = link.strip() if link_place == "End of post" else ""

    # ---- attachment
    uploaded = st.file_uploader("Attachment (optional)", type=["jpg", "jpeg", "png", "gif", "mp4", "pdf"])
    attachment, attachment_problem = None, ""
    if uploaded:
        data = uploaded.getvalue()
        try:
            kind = check_attachment(uploaded.name, data)
            if kind == "image":
                st.image(data)
                label = st.text_input("Alt text (required)", max_chars=4000)
            else:
                if kind == "video":
                    st.video(data)
                else:
                    st.caption(f"PDF: {uploaded.name}, {len(PdfReader(io.BytesIO(data)).pages)} pages")
                    st.download_button("Open PDF preview", data, uploaded.name, "application/pdf")
                label = st.text_input("Title (required)", max_chars=400)
            attachment = {"kind": kind, "data": data, "label": label.strip()}
            if not label.strip():
                attachment_problem = "Add the alt text or title for your attachment."
        except AppError as error:
            attachment_problem = str(error)
            st.error(attachment_problem)

    # ---- generate
    has_draft = "draft" in st.session_state
    first, second = st.columns(2)
    generate = first.button("Generate Post", type="primary", disabled=not keys["GROQ_API_KEY"])
    regenerate = second.button("Regenerate", disabled=not (has_draft and keys["GROQ_API_KEY"]))
    auto_now = False
    if generate or regenerate:
        if not topic.strip():
            st.warning("Please enter a topic.")
        else:
            options = {
                "topic": topic.strip(), "audience": audience.strip(), "key_points": key_points.strip(),
                "tone": tone, "goal": goal, "length": LENGTHS[length_name], "language": language,
                "hashtag_count": hashtag_count, "bold_on": bold_on, "link_in_post": link_in_post,
            }
            try:
                with st.spinner("Writing your post..."):
                    post = generate_post(keys["GROQ_API_KEY"], model, options)
                hook = post["hooks"][0]
                st.session_state.post = post
                st.session_state.hook_choice = hook
                st.session_state.active_hook = hook
                st.session_state.draft = compose(hook, post["body"], post["hashtags"], link_in_post)
                st.session_state.pop("result", None)
                st.session_state.pop("confirm", None)
                auto_now = auto_publish
            except AppError as error:
                st.error(str(error))

    if "draft" not in st.session_state:
        return

    # ---- edit and preview
    post = st.session_state.post
    st.radio("Choose a hook", post["hooks"], key="hook_choice", on_change=change_hook)
    if "hook_note" in st.session_state:
        st.info(st.session_state.pop("hook_note"))
    if post["missing"]:
        st.info("To make this stronger, add these to Key points:\n\n- " + "\n- ".join(post["missing"]))
    if post["visual"]:
        st.caption(f"Visual idea: {post['visual']}")

    st.text_area("Edit your post (**text** becomes bold)", key="draft", height=350)
    final = format_post(st.session_state.draft, bold_on)
    length = post_length(final)

    st.subheader("Preview")
    with st.container(border=True):
        st.text(final)
    st.caption(f"{length} / {MAX_CHARS} characters. Verify all facts before publishing.")
    if link.strip() and not link_in_post:
        st.caption("Copy this link into the first comment:")
        st.code(link.strip(), language=None)

    problems = []
    if not final:
        problems.append("The post is empty.")
    if length > MAX_CHARS:
        problems.append(f"The post is {length - MAX_CHARS} characters over the limit.")
    if attachment_problem:
        problems.append(attachment_problem)
    if not account:
        problems.append("Connect LinkedIn to publish.")
    for problem in problems:
        st.warning(problem)

    # ---- publish
    if auto_now:
        if post["missing"]:
            st.warning("Auto-publish skipped: the post needs details from you. Review it first.")
        elif not problems:
            do_publish(final, account, version, attachment)
    if st.button("Publish to LinkedIn", disabled=bool(problems)):
        st.session_state.confirm = True
    if st.session_state.get("confirm") and not problems:
        st.warning("Publish this post to your public profile?")
        yes, no = st.columns(2)
        if yes.button("Yes, publish now"):
            st.session_state.confirm = False
            do_publish(final, account, version, attachment)
        if no.button("Cancel"):
            st.session_state.confirm = False
            st.rerun()

    if "result" in st.session_state:
        status, message = st.session_state.result
        if status == "ok":
            st.success("Published!")
            st.link_button("View post", message)
        else:
            st.error(message)


if __name__ == "__main__":
    main()
