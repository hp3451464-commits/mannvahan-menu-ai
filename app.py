import difflib
import hashlib
import io
from pathlib import Path
import re

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from content_safety import (
    DEFAULT_CLAUDE_MODEL,
    ImageModerationError,
    check_image_with_claude,
    find_disallowed_text,
)


def clean(text):
    return re.sub(r"[^\w]", "", text).casefold()


def _number_tokens(text):
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.findall(r"\d+", normalized)


def _similarity(left, right):
    return difflib.SequenceMatcher(None, clean(left), clean(right), autojunk=False).ratio()


def _ocr_lines_for_variant(processed, scale, image_size, psm):
    data = pytesseract.image_to_data(
        processed,
        config=f"--oem 3 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    grouped = {}
    confidences = []
    image_width, image_height = image_size

    for index, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < 0:
            continue

        x = max(0, round(int(data["left"][index]) / scale))
        y = max(0, round(int(data["top"][index]) / scale))
        right = min(image_width, round((int(data["left"][index]) + int(data["width"][index])) / scale))
        bottom = min(image_height, round((int(data["top"][index]) + int(data["height"][index])) / scale))
        if right <= x or bottom <= y:
            continue

        key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index],
        )
        grouped.setdefault(key, []).append((x, y, right - x, bottom - y, text))
        confidences.append(confidence)

    lines = [sorted(words, key=lambda word: word[0]) for words in grouped.values()]
    lines.sort(key=lambda line: min(word[1] for word in line))
    average_confidence = sum(confidences) / len(confidences) if confidences else 0
    score = average_confidence + min(len(confidences), 30) * 0.5
    return lines, score


def read_lines(img):
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = 2
    enlarged = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(enlarged)
    _, threshold = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants = (enhanced, threshold, cv2.bitwise_not(threshold))

    candidates = [
        _ocr_lines_for_variant(variant, scale, img.size, psm)
        for variant in variants
        for psm in (6, 11)
    ]
    return max(candidates, key=lambda candidate: candidate[1])[0]


def detected_text(lines):
    return "\n".join(" ".join(word[4] for word in line) for line in lines)


def draw_ocr_boxes(img, lines):
    annotated = img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width = max(1, round(min(img.size) / 500))
    for line in lines:
        for x, y, word_width, word_height, _ in line:
            draw.rectangle(
                (x, y, x + word_width, y + word_height),
                outline=(255, 40, 40),
                width=width,
            )
    return annotated


def _best_span(target, words, exact_numbers=False):
    target_word_count = max(1, len(target.split()))
    min_words = max(1, target_word_count - 1)
    max_words = min(len(words), target_word_count + 2)
    best = None

    for start in range(len(words)):
        for end in range(start + min_words, min(len(words), start + max_words) + 1):
            span = words[start:end]
            candidate = " ".join(word[4] for word in span)
            if exact_numbers and _number_tokens(candidate) != _number_tokens(target):
                continue
            score = _similarity(target, candidate)
            if best is None or score > best[0]:
                best = (score, span, candidate)
    return best


def _match_threshold(text):
    length = len(clean(text))
    if length <= 3:
        return 0.66
    if length <= 6:
        return 0.82
    return 0.76


def find(lines, item, old):
    old_numbers = _number_tokens(old)
    best_match = None

    for line in lines:
        item_match = _best_span(item, line, exact_numbers=True) if item else None
        item_score = item_match[0] if item_match else 1.0
        if item and item_score < _match_threshold(item):
            continue

        old_match = _best_span(old, line, exact_numbers=True)
        if old_match is None:
            continue
        old_score, words, candidate = old_match
        if old_numbers and _number_tokens(candidate) != old_numbers:
            continue
        if old_score < _match_threshold(old):
            continue

        score = old_score + item_score
        if best_match is None or score > best_match[0]:
            best_match = (score, words)

    if best_match is None:
        return None

    words = best_match[1]
    if old_numbers:
        line = next(line for line in lines if all(word in line for word in words))
        first_index = line.index(words[0])
        if first_index > 0 and "₹" in line[first_index - 1][4]:
            words = line[first_index - 1 : first_index] + words
    return words


def closest_line(lines, item, old):
    best = None
    for line in lines:
        line_text = " ".join(word[4] for word in line)
        old_match = _best_span(old, line)
        old_score = old_match[0] if old_match else 0.0
        item_match = _best_span(item, line) if item else None
        item_score = item_match[0] if item_match else 1.0
        score = (old_score + item_score) / 2
        if best is None or score > best[0]:
            best = (score, line_text)
    return best[1] if best else None


_WORD_ALIASES = {
    "change": ("change", "changes", "changed", "changing", "badal", "badlo", "kar", "karo", "kara"),
    "price": ("price", "prices", "rate", "daam", "kimat", "keemat"),
    "currency": ("rupee", "rupees", "rupess", "rupya", "rupaye", "rs", "inr"),
    "as": ("as",),
    "to": ("to", "into"),
}
_COMMAND_NOISE = {
    "a", "an", "and", "at", "cha", "che", "chi", "chya", "for", "from",
    "item", "line", "name", "new", "of", "old", "on", "please", "the",
}


def _command_tokens(command):
    return re.findall(r"₹|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[^\W\d_]+", command, flags=re.UNICODE)


def _canonical_word(token):
    token = token.casefold()
    for canonical, aliases in _WORD_ALIASES.items():
        if token in aliases:
            return canonical

    best_alias = None
    best_score = 0.0
    for canonical, aliases in _WORD_ALIASES.items():
        for alias in aliases:
            score = difflib.SequenceMatcher(None, token, alias, autojunk=False).ratio()
            if score > best_score:
                best_alias = canonical
                best_score = score

    threshold = 0.9 if len(token) < 4 else 0.78 if len(token) < 5 else 0.72
    return best_alias if best_score >= threshold else token


def _item_name(tokens):
    ignored = {"change", "price", "currency", "as", "to"}
    words = [
        token for token in tokens
        if token != "₹"
        and not _number_tokens(token)
        and _canonical_word(token) not in ignored
        and token.casefold() not in _COMMAND_NOISE
    ]
    return " ".join(word.title() for word in words)


def _price_from_ocr(item, lines):
    matches = []
    for line in lines:
        item_match = _best_span(item, line, exact_numbers=True)
        if item_match and item_match[0] >= _match_threshold(item):
            matches.append((item_match[0], line))

    if not matches:
        return None, "I couldn't find a clear OCR line for this item. Please include its current price."

    best_score = max(score for score, _ in matches)
    best_lines = [line for score, line in matches if best_score - score <= 0.03]
    unique_lines = {tuple(line) for line in best_lines}
    if len(unique_lines) != 1:
        return None, "More than one menu line could match this item. Please include the current price explicitly."

    line = list(next(iter(unique_lines)))
    prices = _number_tokens(" ".join(word[4] for word in line))
    if len(prices) != 1:
        return None, "I couldn't identify exactly one current price on this item line. Please include it explicitly."
    return prices[0], None


def _interpret_command(command, lines):
    command = command.strip()
    if not command:
        return None, "The command is empty."

    if "=" in command:
        left, new = command.split("=", 1)
        if ":" in left:
            item, old = left.split(":", 1)
            item, old, new = item.strip(), old.strip(), new.strip()
            if item and old and new:
                return f"{item} : {old} = {new}", None
        else:
            old, new = left.strip(), new.strip()
            if old and new:
                return f"{old} = {new}", None
        return None, "The existing rule needs text on both sides of `=`."

    tokens = _command_tokens(command)
    canonical = [_canonical_word(token) for token in tokens]
    price_index = next((i for i, word in enumerate(canonical) if word == "price"), None)

    if price_index is not None:
        prefix_item = _item_name(tokens[:price_index])
        suffix_end = next(
            (
                i for i in range(price_index + 1, len(tokens))
                if canonical[i] == "to" or _number_tokens(tokens[i])
            ),
            len(tokens),
        )
        suffix_item = _item_name(tokens[price_index + 1 : suffix_end])
        item = prefix_item or suffix_item
        if not item:
            return None, "I couldn't identify which menu item you mean."

        amount_positions = [(i, token) for i, token in enumerate(tokens) if _number_tokens(token)]
        if len(amount_positions) == 2:
            (old_index, old), (new_index, new) = amount_positions
            if not any(canonical[i] == "to" for i in range(old_index + 1, new_index)):
                return None, "Please state the price change as `old price to new price`."
            return f"{item} : {old} = {new}", None
        if len(amount_positions) == 1:
            new = amount_positions[0][1]
            old, error = _price_from_ocr(item, lines)
            if error:
                return None, error
            return f"{item} : {old} = {new}", None
        return None, "Please specify the new price, and the old price too if it is not clear on the OCR line."

    separators = [i for i, word in enumerate(canonical) if word in {"as", "to"}]
    if separators:
        separator = separators[-1]
        old = _item_name(tokens[:separator])
        new = _item_name(tokens[separator + 1 :])
        if old and new:
            return f"{old} = {new}", None
        return None, "I couldn't tell which text should be replaced and what it should become."

    return None, "I couldn't identify a rename or price-change pattern. Please clarify using `old = new` or `item : old price = new price`."


def _split_commands(text):
    return [
        command.strip()
        for command in re.split(r"\r?\n|,\s*(?!\d)", text)
        if command.strip()
    ]


def _interpret_commands(commands, lines):
    rules = []
    unclear = []
    for index, command in enumerate(commands):
        rule, error = _interpret_command(command, lines)
        if rule:
            rules.append(rule)
        else:
            unclear.append({"index": index, "command": command, "reason": error})

    # Apply price edits before renames so both can target the original OCR line.
    rules.sort(key=lambda rule: 0 if " : " in rule.split("=", 1)[0] else 1)
    return rules, unclear


def _estimate_background_color(arr, box):
    x1, y1, x2, y2 = box
    pad = max(2, min(6, round((y2 - y1) * 0.15)))
    outer_x1, outer_y1 = max(0, x1 - pad), max(0, y1 - pad)
    outer_x2, outer_y2 = min(arr.shape[1], x2 + pad), min(arr.shape[0], y2 + pad)
    region = arr[outer_y1:outer_y2, outer_x1:outer_x2]
    background_mask = np.ones(region.shape[:2], dtype=bool)
    background_mask[y1 - outer_y1 : y2 - outer_y1, x1 - outer_x1 : x2 - outer_x1] = False
    background = region[background_mask]
    if background.size == 0:
        return np.median(arr.reshape(-1, 3), axis=0)
    return np.median(background, axis=0)


def _estimate_text_color(arr, box):
    x1, y1, x2, y2 = box
    background_color = _estimate_background_color(arr, box)
    crop = arr[y1:y2, x1:x2]

    if crop.size == 0:
        return (0, 0, 0)

    differences = np.linalg.norm(crop.astype(float) - background_color, axis=2)
    cutoff = max(18, float(np.percentile(differences, 75)))
    foreground = crop[differences >= cutoff]
    if foreground.size == 0:
        foreground = crop.reshape(-1, 3)[np.argmax(differences)]
        return tuple(int(channel) for channel in foreground)
    color = np.median(foreground, axis=0)
    return tuple(int(channel) for channel in color)


def _source_glyph_mask(img, box):
    arr = np.asarray(img.convert("RGB"))
    x1, y1, x2, y2 = box
    crop = arr[y1:y2, x1:x2]
    background = _estimate_background_color(arr, box)
    text_color = _estimate_text_color(arr, box)
    background_distance = np.linalg.norm(crop.astype(float) - background, axis=2)
    text_distance = np.linalg.norm(crop.astype(float) - np.asarray(text_color), axis=2)
    mask = (text_distance <= background_distance + 2) & (background_distance > 12)

    if not mask.any():
        cutoff = max(18, float(np.percentile(background_distance, 65)))
        mask = background_distance >= cutoff

    positions = np.argwhere(mask)
    if positions.size == 0:
        return None, None
    top, left = positions.min(axis=0)
    bottom, right = positions.max(axis=0) + 1
    return mask[top:bottom, left:right], (int(left), int(top))


def _render_font_mask(font, text, tracking: float = 0.0):
    bounds = font.getbbox(text or "Ag", anchor="ls")
    text_width = _text_advance(font, text or "Ag", tracking)
    pad = 6
    glyph_left = min(0, bounds[0])
    glyph_right = max(bounds[2], int(np.ceil(text_width)))
    width = max(1, glyph_right - glyph_left + pad * 2)
    height = max(1, bounds[3] - bounds[1] + pad * 2)
    baseline = pad - bounds[1]
    origin_x = pad - glyph_left
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)

    if not tracking:
        draw.text((origin_x, baseline), text, font=font, fill=255, anchor="ls")
    else:
        x = origin_x
        for character in text:
            draw.text((x, baseline), character, font=font, fill=255, anchor="ls")
            x += font.getlength(character) + tracking

    mask = np.asarray(image) > 80
    positions = np.argwhere(mask)
    if positions.size == 0:
        return None, None
    top, left = positions.min(axis=0)
    bottom, right = positions.max(axis=0) + 1
    return mask[top:bottom, left:right], int(baseline - top)


def _text_advance(font, text, tracking):
    if not tracking:
        return font.getlength(text)
    return sum(font.getlength(character) for character in text) + tracking * max(0, len(text) - 1)


def _shape_similarity(target, candidate):
    target_height, target_width = target.shape
    candidate_height, candidate_width = candidate.shape
    x_offsets = {0, target_width - candidate_width, (target_width - candidate_width) // 2}
    y_offsets = {0, target_height - candidate_height, (target_height - candidate_height) // 2}
    best = 0.0

    for x_offset in x_offsets:
        for y_offset in y_offsets:
            left = min(0, x_offset)
            top = min(0, y_offset)
            right = max(target_width, x_offset + candidate_width)
            bottom = max(target_height, y_offset + candidate_height)
            target_canvas = np.zeros((bottom - top, right - left), dtype=bool)
            candidate_canvas = np.zeros_like(target_canvas)
            target_canvas[-top : -top + target_height, -left : -left + target_width] = target
            candidate_canvas[
                y_offset - top : y_offset - top + candidate_height,
                x_offset - left : x_offset - left + candidate_width,
            ] = candidate
            union = np.count_nonzero(target_canvas | candidate_canvas)
            if union:
                score = np.count_nonzero(target_canvas & candidate_canvas) / union
                best = max(best, score)
    return best


def _font_files():
    roots = (
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/usr/lib/fonts"),
        Path(__file__).resolve().parent / "fonts",
    )
    paths = {}
    for root in roots:
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.casefold() in {".ttf", ".otf"}:
                    paths[str(path.resolve())] = path
    return sorted(paths.values(), key=lambda path: path.name.casefold())


def _font_label(font, source, uploaded_name=None):
    family, style = font.getname()
    if uploaded_name:
        return f"Uploaded: {uploaded_name} ({family} {style})"
    path = Path(source)
    location = "\\".join(path.parts[-3:])
    return f"{family} {style} ({location})"


def _rank_fonts(
    img,
    words,
    uploaded_font=None,
    uploaded_name=None,
    replacement_text=None,
    limit=5,
):
    box = (
        min(word[0] for word in words),
        min(word[1] for word in words),
        max(word[0] + word[2] for word in words),
        max(word[1] + word[3] for word in words),
    )
    target, target_offset = _source_glyph_mask(img, box)
    if target is None or target_offset is None:
        return []

    reference = " ".join(word[4] for word in words)
    sources = (
        [(uploaded_font, uploaded_name)]
        if uploaded_font is not None
        else [(str(path), None) for path in _font_files()]
    )
    ranked = []

    for source, name in sources:
        try:
            reference_font = _load_font(100, source)
            reference_mask, _ = _render_font_mask(reference_font, reference)
            if reference_mask is None:
                continue

            base_size = max(6, round(100 * target.shape[0] / reference_mask.shape[0]))
            best = None
            for size in sorted({max(6, base_size - 1), base_size, base_size + 1}):
                font = _load_font(size, source)
                for tracking in (0.0, -0.5, 0.5, -1.0, 1.0):
                    rendered, baseline_in_glyph = _render_font_mask(font, reference, tracking)
                    if rendered is None or baseline_in_glyph is None:
                        continue
                    score = _shape_similarity(target, rendered)
                    if best is None or score > best["score"]:
                        best = {
                            "score": score,
                            "size": size,
                            "tracking": tracking,
                            "baseline_offset": target_offset[1] + baseline_in_glyph,
                            "source": source,
                            "label": _font_label(font, source, name),
                        }
            if best and replacement_text:
                _load_font(best["size"], source).getbbox(replacement_text, anchor="ls")
        except OSError as exc:
            if uploaded_font is not None:
                raise ValueError(
                    f"The uploaded font cannot render the detected text "
                    f"{reference!r} or replacement {replacement_text!r}."
                ) from exc
            continue

        if best:
            ranked.append(best)

    return sorted(ranked, key=lambda font: font["score"], reverse=True)[:limit]


def _alignment_for_words(img, lines, words, old):
    if _number_tokens(old):
        return "right"
    line = next((line for line in lines if all(word in line for word in words)), words)
    line_left = min(word[0] for word in line)
    line_right = max(word[0] + word[2] for word in line)
    line_center = (line_left + line_right) / 2
    if abs(line_center - img.width / 2) <= img.width * 0.04:
        return "center"
    words_left = min(word[0] for word in words)
    if words_left > line_left + (line_right - line_left) * 0.65:
        return "right"
    return "left"


def _font_options_for_rules(img, rules, lines, uploaded_font=None, uploaded_name=None):
    options = []
    for rule in rules:
        left, replacement = rule.split("=", 1)
        item, old = left.split(":", 1) if ":" in left else ("", left)
        words = find(lines, item.strip(), old.strip())
        options.append(
            _rank_fonts(
                img,
                words,
                uploaded_font,
                uploaded_name,
                replacement.strip(),
            )
            if words
            else []
        )
    return options


def _load_font(size, font_source):
    if font_source is not None:
        if isinstance(font_source, bytes):
            font_source = io.BytesIO(font_source)
        if hasattr(font_source, "seek"):
            font_source.seek(0)
        return ImageFont.truetype(font_source, size)

    for path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_tracked_text(draw, position, text, font, fill, tracking):
    x, baseline = position
    if not tracking:
        draw.text((x, baseline), text, font=font, fill=fill, anchor="ls")
        return
    for character in text:
        draw.text((x, baseline), character, font=font, fill=fill, anchor="ls")
        x += font.getlength(character) + tracking


def replace(img, words, new, font_source=None, fit=None, alignment="left"):
    x1 = min(word[0] for word in words)
    y1 = min(word[1] for word in words)
    x2 = max(word[0] + word[2] for word in words)
    y2 = max(word[1] + word[3] for word in words)
    arr = np.asarray(img.convert("RGB")).copy()
    text_color = _estimate_text_color(arr, (x1, y1, x2, y2))

    pad = max(2, round((y2 - y1) * 0.08))
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    mask[
        max(y1 - pad, 0) : min(y2 + pad, arr.shape[0]),
        max(x1 - pad, 0) : min(x2 + pad, arr.shape[1]),
    ] = 255
    cleaned = Image.fromarray(cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA))

    reference = " ".join(word[4] for word in words)
    if "₹" in reference and "₹" not in new:
        new = "₹" + new

    box_height = max(1, y2 - y1)
    reference_font = _load_font(100, font_source)
    try:
        _, ref_top, _, ref_bottom = reference_font.getbbox(reference or "Ag")
    except OSError:
        _, ref_top, _, ref_bottom = reference_font.getbbox("Ag")
    font_size = fit["size"] if fit else max(8, round(100 * box_height / max(1, ref_bottom - ref_top)))
    tracking = fit["tracking"] if fit else 0.0
    if fit:
        baseline_offset = fit["baseline_offset"]
    else:
        try:
            baseline_offset = max(
                1,
                -_load_font(font_size, font_source).getbbox(reference or "Ag", anchor="ls")[1],
            )
        except OSError:
            baseline_offset = max(1, -_load_font(font_size, font_source).getbbox("Ag", anchor="ls")[1])
    font = _load_font(font_size, font_source)
    draw = ImageDraw.Draw(cleaned)
    box_width = max(1, x2 - x1)
    text_width = _text_advance(font, new, tracking)
    if text_width > box_width and font_size > 8:
        scale = box_width / text_width
        font_size = max(8, round(font_size * scale))
        tracking *= scale
        baseline_offset = max(1, round(baseline_offset * scale))
        font = _load_font(font_size, font_source)

    text_width = _text_advance(font, new, tracking)
    if alignment == "right":
        x = x2 - text_width
    elif alignment == "center":
        x = (x1 + x2 - text_width) / 2
    else:
        x = x1
    _draw_tracked_text(draw, (x, y1 + baseline_offset), new, font, text_color, tracking)
    return cleaned


def edit(img, commands, font_source=None, lines=None, font_configs=None):
    lines = read_lines(img) if lines is None else lines
    font_configs = font_configs or {}
    missed = []
    out = img.convert("RGB")

    for command_index, command in enumerate(filter(str.strip, commands.splitlines())):
        try:
            left, new = command.split("=", 1)
            item, old = left.split(":", 1) if ":" in left else ("", left)
            item, old, new = item.strip(), old.strip(), new.strip()
            if not old or not new:
                raise ValueError
        except ValueError:
            missed.append((command, None))
            continue

        words = find(lines, item, old)
        if words:
            config = font_configs.get(command_index, {})
            selected_source = config.get("source", font_source)
            out = replace(
                out,
                words,
                new,
                selected_source,
                config.get("fit"),
                _alignment_for_words(img, lines, words, old),
            )
        else:
            missed.append((command, closest_line(lines, item, old)))

    return out, missed


if __name__ == "__main__":
    import streamlit as st
    from streamlit.errors import StreamlitSecretNotFoundError
    from menu_workflow import (
        authenticate,
        change_password,
        close_flagged_submission,
        create_initial_users,
        create_flagged_submission,
        create_request,
        get_current_menu,
        get_flagged_submissions,
        get_pending_requests,
        get_staff_edit_status,
        get_users,
        get_user_flagged_submissions,
        get_user_requests,
        get_user_staff_edits,
        get_version_history,
        image_file,
        init_db,
        review_request,
        reset_user_password,
        save_staff_edit,
        user_count,
    )

    st.set_page_config(page_title="Menu Approval Workflow")
    init_db()
    st.title("Menu Card Editor")

    if user_count() == 0:
        try:
            initial_users = st.secrets["initial_users"]
        except (KeyError, StreamlitSecretNotFoundError):
            initial_users = None

        if initial_users is not None:
            try:
                create_initial_users(
                    initial_users.get("manager_username"),
                    initial_users.get("manager_password"),
                    initial_users.get("staff_username"),
                    initial_users.get("staff_password"),
                )
            except ValueError as exc:
                st.error(f"Initial account setup failed: {exc}")
                st.stop()

        if user_count() == 0:
            st.info(
                "No accounts exist yet. In Community Cloud, add the "
                "`initial_users` settings in this app's Secrets. Locally, run "
                "`py -3 setup_users.py`."
            )
            st.stop()

    if "auth_user" not in st.session_state:
        with st.form("login_form"):
            st.subheader("Login")
            login_name = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button("Log in")
        if login_submitted:
            authenticated_user = authenticate(login_name, login_password)
            if authenticated_user:
                st.session_state["auth_user"] = authenticated_user
                st.rerun()
            st.error("Invalid username or password.")
        st.stop()

    user = st.session_state["auth_user"]
    st.sidebar.write(f"Signed in as **{user['username']}** ({user['role']})")
    if st.sidebar.button("Log out"):
        for key in (
            "auth_user",
            "workflow_page",
            "staff_preview",
            "staff_result",
            "staff_commands",
            "staff_source_mode",
            "staff_blocked_submission",
            "staff_safety_approved_signature",
            "staff_safety_approved_mode",
            "image_safety_cache",
        ):
            st.session_state.pop(key, None)
        st.rerun()

    if st.session_state.pop("open_submit_request", False):
        st.session_state["workflow_page"] = "Submit Request"

    pages = (
        ["Current Menu", "Submit Request", "My Requests", "Password & Account"]
        if user["role"] == "staff"
        else ["Current Menu", "Review Requests", "Password & Account", "Manage Users"]
    )
    page = st.sidebar.radio("Page", pages, key="workflow_page")
    flash = st.session_state.pop("workflow_flash", None)
    if flash:
        if flash[0] == "success":
            st.success(flash[1])
        elif flash[0] == "warning":
            st.warning(flash[1])
        else:
            st.info(flash[1])

    if page == "Current Menu":
        st.header("Current Menu")
        current = get_current_menu()
        if current:
            st.image(
                str(image_file(current["image_path"])),
                alt="Current approved menu",
                width="stretch",
            )
            st.caption(
                f"Version {current['id']} approved by {current['approved_by']} "
                f"on {current['created_at']}."
            )
        else:
            st.info("There is no approved menu yet. Submit a request for the manager to review.")

        versions = get_version_history()
        if versions:
            with st.expander("Approved version history"):
                for version in versions:
                    st.markdown(
                        f"**Version {version['id']}** — approved by "
                        f"{version['approved_by']} on {version['created_at']}"
                    )
                    st.image(
                        str(image_file(version["image_path"])),
                        alt=f"Approved menu version {version['id']}",
                        width="stretch",
                    )

    elif page == "My Requests":
        st.header("My Requests")
        requests = get_user_requests(user["id"])
        flagged_submissions = get_user_flagged_submissions(user["id"])
        staff_edits = get_user_staff_edits(user["id"])
        if not requests and not flagged_submissions and not staff_edits:
            st.info("You have no requests or saved edits yet.")
        for request in requests:
            with st.container(border=True):
                st.subheader(f"Request {request['id']} — {request['status'].title()}")
                st.caption(f"Submitted {request['created_at']}")
                st.text("Commands")
                st.code(request["commands"])
                if request["interpreted_rules"]:
                    st.text("Interpreted rules")
                    st.code(request["interpreted_rules"])
                if request["reason"]:
                    st.caption(f"Manager note: {request['reason']}")
                if request["status"] == "stale":
                    st.warning("The current menu changed. Resubmit these commands against the latest menu.")
                    if st.button(
                        "Resubmit with current menu",
                        key=f"resubmit_{request['id']}",
                    ):
                        st.session_state["staff_commands"] = request["commands"]
                        st.session_state["staff_source_mode"] = "Current Menu"
                        st.session_state["open_submit_request"] = True
                        st.rerun()
        if flagged_submissions:
            st.subheader("Blocked submissions")
            for flagged in flagged_submissions:
                with st.container(border=True):
                    state = "Reviewed by manager" if flagged["closed_at"] else "Blocked"
                    st.subheader(f"Submission {flagged['id']} — {state}")
                    st.caption(f"Submitted {flagged['created_at']}")
                    st.error(flagged["reason"])
                    st.code(flagged["commands"])
                    st.caption(
                        "The flagged source image was not retained. Its SHA-256 "
                        f"fingerprint starts with `{flagged['image_sha256'][:12]}`."
                    )
                    if flagged["manager_note"]:
                        st.caption(f"Manager note: {flagged['manager_note']}")
        if staff_edits:
            st.subheader("My private saved edits")
            for staff_edit in staff_edits:
                with st.expander(
                    f"Private edit {staff_edit['id']} — {staff_edit['created_at']}"
                ):
                    st.code(staff_edit["commands"])
                    saved_image = image_file(staff_edit["image_path"])
                    st.image(str(saved_image), alt="Your private saved edit", width="stretch")
                    st.download_button(
                        "Download private edit",
                        saved_image.read_bytes(),
                        f"private_menu_edit_{staff_edit['id']}.png",
                        "image/png",
                        key=f"private_edit_download_{staff_edit['id']}",
                    )

    elif page == "Review Requests":
        st.header("Manager Review")
        flagged_submissions = get_flagged_submissions()
        requests = get_pending_requests()
        if not requests and not flagged_submissions:
            st.info("There are no pending requests.")
        if flagged_submissions:
            st.subheader("Blocked submissions — manager attention")
            st.caption(
                "Flagged submissions cannot be approved. The source image is not "
                "stored or displayed; review the reported commands and reason."
            )
            for flagged in flagged_submissions:
                with st.container(border=True):
                    st.subheader(
                        f"Blocked submission {flagged['id']} from {flagged['requester']}"
                    )
                    st.caption(f"Submitted {flagged['created_at']}")
                    st.error(flagged["reason"])
                    st.text("Staff commands")
                    st.code(flagged["commands"])
                    st.caption(
                        "Source image SHA-256 fingerprint: "
                        f"`{flagged['image_sha256'][:16]}`"
                    )
                    manager_note = st.text_input(
                        "Optional manager note",
                        key=f"flag_note_{flagged['id']}",
                    )
                    if st.button(
                        "Close flagged alert",
                        key=f"close_flag_{flagged['id']}",
                    ):
                        closed = close_flagged_submission(
                            flagged["id"],
                            user["id"],
                            manager_note,
                        )
                        if closed:
                            st.session_state["workflow_flash"] = (
                                "info",
                                f"Flagged submission {flagged['id']} was reviewed and closed. "
                                "It was not approved or added to the menu.",
                            )
                        else:
                            st.session_state["workflow_flash"] = (
                                "warning",
                                f"Flagged submission {flagged['id']} is already closed.",
                            )
                        st.rerun()
        if requests:
            st.subheader("Pending menu change requests")
        for request in requests:
            with st.container(border=True):
                st.subheader(f"Request {request['id']} from {request['requester']}")
                st.caption(f"Submitted {request['created_at']}")
                if request["quota_request"]:
                    st.info(
                        "This is the staff member's 4th edit request. Approving it "
                        "updates Current Menu and resets their three private saves."
                    )
                st.text("Staff commands")
                st.code(request["commands"])
                st.text("Interpreted rules")
                st.code(request["interpreted_rules"])

                old_column, new_column = st.columns(2)
                with old_column:
                    st.markdown("**Image edited by staff**")
                    if request["old_image_path"]:
                        st.image(
                            str(image_file(request["old_image_path"])),
                            alt=f"Request {request['id']} original image",
                            width="stretch",
                        )
                    else:
                        st.info("No previous image was supplied.")
                with new_column:
                    st.markdown("**Proposed menu**")
                    st.image(
                        str(image_file(request["new_image_path"])),
                        alt=f"Request {request['id']} proposed image",
                        width="stretch",
                    )

                reason = st.text_area(
                    "Optional decision reason",
                    key=f"review_reason_{request['id']}",
                )
                approve_column, reject_column = st.columns(2)
                if approve_column.button(
                    "Approve",
                    key=f"approve_{request['id']}",
                ):
                    decision = review_request(
                        request["id"],
                        user["id"],
                        "approve",
                        reason,
                    )
                    if decision == "approved":
                        st.session_state["workflow_flash"] = (
                            "success",
                            f"Request {request['id']} approved. It is now the Current Menu.",
                        )
                    elif decision == "stale":
                        st.session_state["workflow_flash"] = (
                            "warning",
                            f"Request {request['id']} was not approved because the Current Menu changed. "
                            "The staff member must resubmit.",
                        )
                    else:
                        st.session_state["workflow_flash"] = (
                            "warning",
                            f"Request {request['id']} is no longer pending.",
                        )
                    st.rerun()
                if reject_column.button(
                    "Reject",
                    key=f"reject_{request['id']}",
                ):
                    decision = review_request(
                        request["id"],
                        user["id"],
                        "reject",
                        reason,
                    )
                    st.session_state["workflow_flash"] = (
                        "info",
                        f"Request {request['id']} rejected; the Current Menu was not changed."
                        if decision == "rejected"
                        else f"Request {request['id']} is no longer pending.",
                    )
                    st.rerun()

    elif page == "Submit Request":
        st.header("Edit Menu")
        quota_status = get_staff_edit_status(user["id"])
        api_key = ""
        claude_model = DEFAULT_CLAUDE_MODEL
        try:
            anthropic_settings = st.secrets["anthropic"]
            api_key = str(anthropic_settings.get("api_key", "")).strip()
            claude_model = str(
                anthropic_settings.get("model", DEFAULT_CLAUDE_MODEL)
            ).strip()
        except (KeyError, StreamlitSecretNotFoundError):
            pass
        claude_screening_enabled = bool(api_key)

        if not claude_screening_enabled:
            st.warning(
                "Free local mode: OCR and text screening work, but images are not "
                "automatically screened. Every edit must be approved by a manager."
            )
            if quota_status["pending_request_id"]:
                st.info(
                    f"Manager request {quota_status['pending_request_id']} is pending. "
                    "Wait for the manager's decision before submitting another edit."
                )
        elif quota_status["pending_request_id"]:
            st.warning(
                f"Request "
                f"{quota_status['pending_request_id']} is waiting for manager approval."
            )
        else:
            st.info(
                f"Free private saves left: {quota_status['free_saves_remaining']} of 3. "
                "Private saves do not change the Current Menu."
            )
        current = get_current_menu()
        if current:
            if "staff_source_mode" not in st.session_state:
                st.session_state["staff_source_mode"] = "Current Menu"
            source_mode = st.radio(
                "Image to edit",
                ["Current Menu", "Upload an image"],
                key="staff_source_mode",
            )
        else:
            source_mode = "Upload an image"
            st.info("No current menu exists yet; upload the first menu image.")

        source_upload = None
        if source_mode == "Current Menu" and current:
            source_bytes = image_file(current["image_path"]).read_bytes()
            base_version_id = current["id"]
            source_label = f"Current Menu version {current['id']}"
        else:
            source_upload = st.file_uploader(
                "Menu image to edit",
                type=["png", "jpg", "jpeg"],
                key="staff_menu_upload",
            )
            source_bytes = source_upload.getvalue() if source_upload else None
            base_version_id = current["id"] if current else None
            source_label = source_upload.name if source_upload else "uploaded menu"

        st.session_state.setdefault(
            "staff_commands",
            "Jeera Rice = Dal Rice\nDal Fry : 120 = ₹126",
        )
        commands_text = st.text_area(
            "Commands (one per line or separated by commas)",
            key="staff_commands",
            help="Casual English, romanized Marathi, and the existing old = new rules are supported.",
        )
        font_upload = st.file_uploader(
            "Font override (.ttf), optional",
            type=["ttf"],
            key="staff_font_upload",
        )
        uploaded_font = font_upload.getvalue() if font_upload else None
        font_name = font_upload.name if font_upload else None

        if source_bytes:
            original = Image.open(io.BytesIO(source_bytes)).convert("RGB")
            source_buffer = io.BytesIO()
            original.save(source_buffer, "PNG")
            source_png = source_buffer.getvalue()
            signature = hashlib.sha256(
                source_png
                + b"\0"
                + commands_text.encode("utf-8")
                + b"\0"
                + str(base_version_id).encode("ascii")
                + b"\0"
                + user["id"].to_bytes(8, "big")
                + b"\0"
                + (source_mode.encode("utf-8"))
                + b"\0"
                + (font_name or "").encode("utf-8")
                + (uploaded_font or b"")
            ).hexdigest()
            st.caption(f"Editing from: {source_label}")

            screening_mode = "claude" if claude_screening_enabled else "local"
            if (
                st.session_state.get("staff_safety_approved_signature") != signature
                or st.session_state.get("staff_safety_approved_mode") != screening_mode
            ):
                st.session_state.pop("staff_preview", None)
                st.session_state.pop("staff_result", None)
                st.session_state.pop("staff_safety_approved_signature", None)
                st.session_state.pop("staff_safety_approved_mode", None)

            preview = st.session_state.get("staff_preview")
            if preview and preview["signature"] != signature:
                st.session_state.pop("staff_preview", None)
                st.session_state.pop("staff_result", None)
            blocked = st.session_state.get("staff_blocked_submission")
            if blocked and blocked["signature"] != signature:
                st.session_state.pop("staff_blocked_submission", None)

            if st.button("Interpret commands", key="staff_interpret"):
                lines = read_lines(original)
                flag_reason = find_disallowed_text(
                    commands_text + "\n" + detected_text(lines)
                )
                screening_complete = False
                if flag_reason is None:
                    if not claude_screening_enabled:
                        screening_complete = True
                    else:
                        image_fingerprint = hashlib.sha256(source_png).hexdigest()
                        try:
                            cache_key = f"{claude_model}:{image_fingerprint}"
                            image_cache = st.session_state.setdefault(
                                "image_safety_cache", {}
                            )
                            if cache_key not in image_cache:
                                image_cache[cache_key] = check_image_with_claude(
                                    source_png,
                                    api_key,
                                    claude_model,
                                )
                            flag_reason = image_cache[cache_key]
                            screening_complete = True
                        except ImageModerationError as exc:
                            st.error(str(exc))

                if flag_reason:
                    st.session_state.pop("staff_preview", None)
                    st.session_state.pop("staff_result", None)
                    st.session_state.pop("staff_safety_approved_signature", None)
                    st.session_state.pop("staff_safety_approved_mode", None)
                    blocked = st.session_state.get("staff_blocked_submission")
                    if not blocked or blocked["signature"] != signature:
                        flag_id = create_flagged_submission(
                            user["id"],
                            base_version_id,
                            hashlib.sha256(source_png).hexdigest(),
                            commands_text,
                            flag_reason,
                        )
                        st.session_state["staff_blocked_submission"] = {
                            "signature": signature,
                            "id": flag_id,
                            "reason": flag_reason,
                        }
                elif screening_complete:
                    st.session_state["staff_safety_approved_signature"] = signature
                    st.session_state["staff_safety_approved_mode"] = (
                        "claude" if claude_screening_enabled else "local"
                    )
                    commands = _split_commands(commands_text)
                    rules, unclear = _interpret_commands(commands, lines)
                    font_options = _font_options_for_rules(
                        original,
                        rules,
                        lines,
                        uploaded_font,
                        font_name,
                    )
                    st.session_state["staff_preview"] = {
                        "signature": signature,
                        "base_version_id": base_version_id,
                        "commands": commands,
                        "lines": lines,
                        "rules": rules,
                        "unclear": unclear,
                        "font_options": font_options,
                    }
                    st.session_state.pop("staff_result", None)
                else:
                    st.session_state.pop("staff_preview", None)
                    st.session_state.pop("staff_result", None)
                    st.session_state.pop("staff_safety_approved_signature", None)
                    st.session_state.pop("staff_safety_approved_mode", None)

            blocked = st.session_state.get("staff_blocked_submission")
            if blocked and blocked["signature"] == signature:
                st.error(
                    "This edit was blocked by the safety check. No preview or menu "
                    "request was created."
                )
                st.warning(
                    f"Flagged alert {blocked['id']} was recorded for manager review. "
                    "The flagged image itself was not stored."
                )
            if claude_screening_enabled:
                st.caption(
                    "Safety screening checks text locally and sends the source image to "
                    "Anthropic Claude. Manager approval is still required for the fourth edit."
                )
            else:
                st.caption(
                    "Tesseract OCR and local text screening are free. Image safety "
                    "screening is off, so every edit goes to the manager."
                )

            preview = st.session_state.get("staff_preview")
            if preview and preview["signature"] == signature:
                lines = preview["lines"]
                st.subheader("Detected OCR text")
                ocr_text = detected_text(lines)
                if ocr_text:
                    st.code(ocr_text)
                else:
                    st.warning("No text was detected. Try a clearer image or higher contrast.")
                st.image(
                    draw_ocr_boxes(original, lines),
                    caption="OCR word boxes mapped to the source image",
                    alt="Menu image with OCR-detected words outlined in red",
                    width="stretch",
                )

                st.subheader("Interpreted rules")
                if preview["rules"]:
                    st.code("\n".join(preview["rules"]))
                else:
                    st.info("No editable rules have been interpreted yet.")

                font_configs = {}
                font_labels = []
                choice_fingerprints = []
                st.subheader("Font matching")
                for rule_index, rule in enumerate(preview["rules"]):
                    choices = preview["font_options"][rule_index]
                    if not choices:
                        st.caption(f"No font match could be scored for: {rule}")
                        continue
                    if uploaded_font is not None:
                        chosen = choices[0]
                        st.caption(f"Using uploaded font for `{rule}`: {chosen['label']}")
                    else:
                        labels = [choice["label"] for choice in choices]
                        selected_label = st.selectbox(
                            f"Font for {rule}",
                            labels,
                            key=f"staff_font_choice_{signature[:12]}_{rule_index}",
                        )
                        chosen = next(
                            choice for choice in choices
                            if choice["label"] == selected_label
                        )
                        st.caption(
                            f"Top match: {choices[0]['label']} "
                            f"(shape score {choices[0]['score']:.3f})"
                        )
                    font_configs[rule_index] = {
                        "source": uploaded_font if uploaded_font is not None else chosen["source"],
                        "fit": {
                            "size": chosen["size"],
                            "tracking": chosen["tracking"],
                            "baseline_offset": chosen["baseline_offset"],
                        },
                    }
                    font_labels.append(chosen["label"])
                    choice_fingerprints.append(
                        f"{rule_index}:{chosen['label']}:{chosen['size']}:"
                        f"{chosen['tracking']}:{chosen['baseline_offset']}"
                    )

                result_signature = hashlib.sha256(
                    (signature + "\0" + "\0".join(choice_fingerprints)).encode("utf-8")
                ).hexdigest()
                cached_result = st.session_state.get("staff_result")
                already_submitted = bool(
                    cached_result
                    and cached_result["signature"] == result_signature
                    and cached_result.get("request_id")
                )

                if preview["unclear"]:
                    st.warning("Clarify these commands before editing.")
                    for question in preview["unclear"]:
                        key = f"staff_clarify_{signature[:12]}_{question['index']}"
                        st.text_input(
                            f"Clarify: {question['command']}",
                            key=key,
                            help=question["reason"],
                            placeholder="For example: Dabeli : 20 = 10",
                        )
                    if st.button("Re-interpret clarifications", key="staff_reinterpret"):
                        updated_commands = preview["commands"][:]
                        supplied = False
                        for question in preview["unclear"]:
                            key = f"staff_clarify_{signature[:12]}_{question['index']}"
                            clarification = st.session_state.get(key, "").strip()
                            if clarification:
                                updated_commands[question["index"]] = clarification
                                supplied = True
                        if supplied:
                            rules, unclear = _interpret_commands(updated_commands, lines)
                            font_options = _font_options_for_rules(
                                original,
                                rules,
                                lines,
                                uploaded_font,
                                font_name,
                            )
                            st.session_state["staff_preview"] = {
                                **preview,
                                "commands": updated_commands,
                                "rules": rules,
                                "unclear": unclear,
                                "font_options": font_options,
                            }
                            st.rerun()
                        else:
                            st.warning("Enter a clarification for at least one command.")
                else:
                    if not preview["rules"]:
                        st.info("Enter one or more commands, then interpret them.")
                    if st.button(
                        "Apply changes",
                        key="staff_apply",
                        disabled=not preview["rules"] or already_submitted,
                    ):
                        out, missed = edit(
                            original,
                            "\n".join(preview["rules"]),
                            uploaded_font,
                            lines,
                            font_configs,
                        )
                        output_buffer = io.BytesIO()
                        out.save(output_buffer, "PNG")
                        st.session_state["staff_result"] = {
                            "signature": result_signature,
                            "image": output_buffer.getvalue(),
                            "missed": missed,
                            "fonts": font_labels,
                            "request_id": None,
                        }

                result = st.session_state.get("staff_result")
                if result and result["signature"] == result_signature:
                    edited_image = Image.open(io.BytesIO(result["image"]))
                    st.subheader("Edited image preview")
                    st.image(
                        edited_image,
                        alt="Menu image with requested text changes",
                        width="stretch",
                    )
                    for font_label in result["fonts"]:
                        st.caption(f"Chosen font: {font_label}")
                    for command, closest in result["missed"]:
                        if closest:
                            st.warning(
                                f"Could not match `{command}`. Closest detected line: `{closest}`."
                            )
                        else:
                            st.warning(
                                f"Could not parse `{command}`. Use `old text = new text` "
                                "or `item name : old price = new price`."
                            )
                    if result.get("request_id"):
                        st.success(f"Submitted as request {result['request_id']}.")
                    elif result.get("private_edit_id"):
                        st.success(
                            "Saved privately. The Current Menu was not changed."
                        )
                        st.download_button(
                            "Download saved private edit",
                            result["image"],
                            f"private_menu_edit_{result['private_edit_id']}.png",
                            "image/png",
                            key=f"staff_saved_download_{result['private_edit_id']}",
                        )
                    elif quota_status["pending_request_id"]:
                        st.info(
                            "A manager request is pending. Wait for the manager's "
                            "decision before submitting another edit."
                        )
                    elif not claude_screening_enabled:
                        st.warning(
                            "Local-only safety mode requires manager approval for every edit."
                        )
                        if st.button(
                            "Submit for manager approval",
                            key="staff_submit_local_mode",
                            disabled=bool(result["missed"]) or not preview["rules"],
                        ):
                            quota_request = quota_status["free_saves_remaining"] == 0
                            request_id = create_request(
                                user["id"],
                                preview["base_version_id"],
                                source_png,
                                result["image"],
                                commands_text,
                                "\n".join(preview["rules"]),
                                quota_request=quota_request,
                            )
                            result["request_id"] = request_id
                            st.session_state["staff_result"] = result
                            st.session_state["workflow_flash"] = (
                                "success",
                                f"Request {request_id} submitted for manager approval.",
                            )
                            st.rerun()
                    elif quota_status["free_saves_remaining"] > 0:
                        if st.button(
                            "Save private edit",
                            key="staff_save_private",
                            disabled=bool(result["missed"]) or not preview["rules"],
                        ):
                            try:
                                saved_edit = save_staff_edit(
                                    user["id"],
                                    preview["base_version_id"],
                                    result["image"],
                                    commands_text,
                                )
                            except ValueError as exc:
                                st.error(str(exc))
                            else:
                                result["private_edit_id"] = saved_edit["id"]
                                st.session_state["staff_result"] = result
                                st.session_state["workflow_flash"] = (
                                    "success",
                                    "Private edit saved. Current Menu is unchanged; "
                                    f"{3 - saved_edit['free_saves_used']} free saves remain.",
                                )
                                st.rerun()
                    else:
                        st.warning(
                            "Your three private saves are used. This edit must be "
                            "approved by a manager before it changes the Current Menu."
                        )
                        if st.button(
                            "Submit 4th edit for manager approval",
                            key="staff_submit",
                            disabled=bool(result["missed"]) or not preview["rules"],
                        ):
                            request_id = create_request(
                                user["id"],
                                preview["base_version_id"],
                                source_png,
                                result["image"],
                                commands_text,
                                "\n".join(preview["rules"]),
                                quota_request=True,
                            )
                            result["request_id"] = request_id
                            st.session_state["staff_result"] = result
                            st.session_state["workflow_flash"] = (
                                "success",
                                f"Request {request_id} submitted for manager approval.",
                            )
                            st.rerun()
        else:
            st.info("Choose the Current Menu or upload an image to begin.")

    elif page == "Password & Account":
        st.header("Change your password")
        st.caption("Use a password with at least 12 characters.")
        with st.form("change_my_password", clear_on_submit=True):
            current_password = st.text_input("Current password", type="password")
            new_password = st.text_input("New password", type="password")
            confirm_password = st.text_input("Confirm new password", type="password")
            submitted = st.form_submit_button("Change password")
        if submitted:
            if new_password != confirm_password:
                st.error("The new passwords do not match.")
            else:
                try:
                    change_password(user["id"], current_password, new_password)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success("Your password has been changed.")

    elif page == "Manage Users":
        st.header("Manage user passwords")
        st.caption(
            "Set a new password for another account. Confirm your own manager password "
            "to authorize the reset. Passwords must have at least 12 characters."
        )
        available_users = [
            account for account in get_users(user["id"])
            if account["id"] != user["id"]
        ]
        if not available_users:
            st.info("There are no other user accounts to reset.")
        else:
            users_by_id = {account["id"]: account for account in available_users}
            with st.form("manager_reset_password", clear_on_submit=True):
                target_user_id = st.selectbox(
                    "Account",
                    list(users_by_id),
                    format_func=lambda account_id: (
                        f"{users_by_id[account_id]['username']} "
                        f"({users_by_id[account_id]['role']})"
                    ),
                )
                manager_password = st.text_input(
                    "Your manager password",
                    type="password",
                )
                new_password = st.text_input(
                    "New password for this account",
                    type="password",
                )
                confirm_password = st.text_input(
                    "Confirm new password",
                    type="password",
                )
                submitted = st.form_submit_button("Reset password")
            if submitted:
                if new_password != confirm_password:
                    st.error("The new passwords do not match.")
                else:
                    try:
                        reset_user_password(
                            user["id"],
                            manager_password,
                            target_user_id,
                            new_password,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.success(
                            f"Password reset for {users_by_id[target_user_id]['username']}. "
                            "Share it with them securely; they can change it from Password & Account."
                        )
