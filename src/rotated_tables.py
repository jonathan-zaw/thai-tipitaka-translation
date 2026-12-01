"""Tables the Thai book prints sideways (a page whose content is rotated a quarter turn).

The text layer of such a page holds each cell in the frame of the table: x runs along the rows and y down the
page. A cell belongs to the column whose header it stands under and to the row whose number stands beside it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def table_cells(pdf_path: Path, page: int):
    """(title lines, header cells, rows): rows are {column index: Thai text}; header cells are [(x centre, text)]."""
    with pymupdf.open(pdf_path) as doc:
        lines = []
        for block in doc[page - 1].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                if text:
                    box = line["bbox"]
                    lines.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box, text))
    lines.sort(key=lambda item: (item[1], item[0]))
    return lines


COLUMN_BOUNDS = [(0, 125), (125, 225), (225, 330), (330, 415), (415, 485), (485, 560), (560, 760)]
DITTO = {"»", "’’", "”", "''", "’", "“"}


def column_of(x: float) -> int:
    for index, (low, high) in enumerate(COLUMN_BOUNDS):
        if low <= x < high:
            return index
    return len(COLUMN_BOUNDS) - 1


def parse_page(pdf_path: Path, page: int):
    """(titles, headers, rows). rows: list of {column: [Thai texts top to bottom]} in table order, one per numbered row."""
    lines = table_cells(pdf_path, page)
    titles = [text for cx, cy, box, text in lines if cy < 110 and not any(column_of(cx) == c for c in ())]
    head = [(cx, cy, text) for cx, cy, box, text in lines if 110 <= cy < 168]
    body = [(cx, cy, text) for cx, cy, box, text in lines if cy >= 168]
    by_name = sorted((cy, text) for cx, cy, text in body if column_of(cx) == 1 and re.search(r"เถร[ีะ]?\*?$", text))
    by_number = sorted((cy, text) for cx, cy, text in body if column_of(cx) == 0)
    # ten numbered rows: the numbers are the anchors; otherwise the thera names, then whatever numbers there are
    if len(by_number) == 10:
        anchors = by_number
    elif len(by_name) == 10 or len(by_name) >= len(by_number):
        anchors = by_name
    else:
        anchors = by_number
    if len(anchors) < 8:
        anchors = by_number
    rows: list[dict[int, list[str]]] = [dict() for _ in anchors]
    if not anchors:
        return titles, head, []
    edges = [(anchors[i][0] + anchors[i + 1][0]) / 2 for i in range(len(anchors) - 1)]
    for cx, cy, text in sorted(body, key=lambda item: item[1]):
        index = sum(1 for edge in edges if cy > edge)
        rows[index].setdefault(column_of(cx), []).append(text)
    for index, row in enumerate(rows):  # a duration cell that holds two periods: the second belongs to the next row
        cell = row.get(3)
        if cell and index + 1 < len(rows) and 3 not in rows[index + 1]:
            joined = " ".join(cell)
            parts = re.findall(r"-?[๐-๙,]+\s*กัป", joined)
            if len(parts) == 2:
                row[3] = [parts[0].lstrip("-")]
                rows[index + 1][3] = [parts[1].lstrip("-")]
    return titles, head, rows


def english_rows(draft: str, count: int) -> list[str]:
    """The draft's text of each numbered row, in order: the lines from its number to the next row's number, joined."""
    lines = [line.strip() for line in draft.splitlines() if line.strip()]
    starts: list[int] = []
    cursor = 0
    while cursor < len(lines) and re.fullmatch(r"\d{1,2}\.?", lines[cursor]):
        cursor += 1  # the draft listed the row numbers together first
    for number in range(1, count + 1):
        for index in range(cursor, len(lines)):
            if re.fullmatch(rf"{number}\.?", lines[index]) or re.match(rf"^{number}\.?\s*[|\s]\s*\S", lines[index]):
                starts.append(index)
                cursor = index + 1
                break
    rows = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        text = " ".join(lines[start:end])
        text = re.sub(rf"^{k + 1}\.?\s*", "", text)
        rows.append(re.sub(r"\s*\|\s*", " ", text).strip())
    return rows


MORE_TYPES = {"ปกติสาวิกา": "Ordinary female disciple", "มหาสาวิกา": "Great female disciple", "อัครสาวิกา": "Chief female disciple"}
MORE_FIELDS = {"กัสสปะ": "Kassapa", "โรมส": "Romasa", "ปัจเจกพุทธะสิขี": "Paccekabuddha, Sikhī", "โพธิพฤกษ์": "The Bodhi tree", "โพธิฤกษ์": "The Bodhi tree", "มหาชน": "A great crowd", "พระพุทธเจ้า": "The Buddha", "เจดีย์ทราย": "A sand stupa", "ภิกษุรูปหนึ่ง": "A bhikkhu", "วิปิสสี": "Vipassī", "ปกุมุตตระ": "Padumuttara", "โกนาคมนะ": "Koṇāgamana", "๗พระองค์ติสสะ": "Seven Buddhas, Tissa", "ปทุมุตตระ": "Padumuttara", "ทีปังกร": "Dīpaṅkara", "ปัจเจกพุทธะ": "Paccekabuddha", "สุจินติตปัจเจกพุทธะ": "Sucintita Paccekabuddha", "โกสิกปัจเจกพุทธะ": "Kosika Paccekabuddha", "สหัสสรังสีปัจเจกพุทธะ": "Sahassaraṃsī Paccekabuddha", "อภิสัมภวปัจเจกพุทธะ": "Abhisambhava Paccekabuddha", "ผุสสปัจเจกพุทธะ": "Phussa Paccekabuddha"}
MORE_ETADAGGA = {"ขยายความ": "Elaborating the meaning", "หลุดพ้นด้วยศรัทธา": "Liberated through faith", "กล่าวสอนภิกษุ": "Instructing the bhikkhus", "จัดแจงเสนาสนะ": "Arranging the lodgings", "แสดงธรรมได้วิจิตร": "Skilled in teaching the Dhamma in varied ways", "มีปัญญาตรัสรู้เร็ว": "Quick in understanding through wisdom", "บรรลุปฏิสัมภิทา": "Attaining the analytical knowledges", "มีบริวารมาก": "Having a large following", "มีปฏิภาณแจ่มแจ้ง": "Having clear ready wit", "ทรงจีวรเศร้าหมอง": "Wearing coarse robes", "มีเสียงไพเราะ": "Having a sweet voice", "ยินดีในฌาน": "Delighting in jhāna", "มีลาภ": "Gaining requisites", "มีปฏิภาณ": "Having ready wit", "สอนนางภิกษุณี": "Instructing the bhikkhunīs", "ยังสกุลให้เลื่อมใส": "Making families confident", "รัตตัญญู": "Of long standing", "มีปัญญามาก": "Having great wisdom", "มีฤทธิ์มาก": "Having great psychic power", "ทรงวินัย": "Expert in the Vinaya", "รู้แจ้งได้เร็ว": "Quick in realising", "ทรงจีวรเศร้าหมองธรรมกถึก": "Wearing coarse robes, Dhamma speaker", "มีตาทิพย์": "Having the divine eye", "ทรงจีวร": "Wearing coarse robes", "เศร้าหมองธรรมกถึก": "Dhamma speaker", "ระลึกชาติ": "Recollecting past lives", "---": "-"}
TYPES = {"ปกติสาวก": "Ordinary disciple", "ปกติ": "Ordinary disciple", "มหาสาวก": "Great disciple", "อัครสาวก": "Chief disciple", "ไม่ใช่สาวก": "Not a disciple"}
PACCEKA = {"โสภิต": "Sobhita", "ปทุม": "Paduma", "สุมังคล": "Sumaṅgala", "ติสส": "Tissa", "อานันท": "Ānanda", "นารท": "Nārada", "สุทัสสน": "Sudassana", "อุปติสส": "Upatissa", "เรวต": "Revata", "สตรังสี": "Sataraṃsi", "โคตม": "Gotama", "สุชาต": "Sujāta", "อุปสันต": "Upasanta", "สุมน": "Sumana", "อัชชุน": "Ajjuna", "อนุรุทธ": "Anuruddha"}
FIELDS = {"อโนมทัสสี": "Anomadassī", "ปทุมุตตระ": "Padumuttara", "สุเมธะ": "Sumedha", "สิทธัตถะ": "Siddhattha", "ปิยทัสสี": "Piyadassī", "วิปัสลี": "Vipassī", "วิปัสสี": "Vipassī", "อัตถทัสสี": "Atthadassī", "สิขี": "Sikhī", "ติสสะ": "Tissa", "เวสสภู": "Vessabhū", "ผุสสะ": "Phussa", "ธัมมทัสสี": "Dhammadassī", "ปัจเจกพุทธะ": "Paccekabuddha", "โกณฑัญญะ": "Koṇḍañña", "สุชาตะ": "Sujāta", "ทีปังกร": "Dīpaṅkara", "กกุสันธะ": "Kakusandha", "สัมมาสัมพุทธะ": "Sammāsambuddha", "พระรัตนตรัย": "The Triple Gem", "พระอรหันต์": "Arahants", "พระสงฆ์": "The Saṅgha", "ผ้าบังสุกุล": "A rag robe", "ภิกษุ": "A bhikkhu", "คนเดินทาง": "A traveller", "ภิกษุสงฆ์": "The community of bhikkhus"}
ETADAGGA = {"มีปัญญา": "Possessing wisdom", "มีฤทธิ์": "Possessing psychic power", "ธุดงค์": "Ascetic practices", "ทิพยจักษ": "Divine eye", "ธรรมกถึก": "Dhamma speaker", "วินัยธร": "Expert in the Vinaya", "รัตตัญญ": "Of long standing", "บันลือสีหนาท": "Roaring the lion's roar", "อยู่ป่า": "Forest dweller", "๕ ตำแหน่งมีพหูสูตรเป็นต้น": "5 positions, having great learning as the first", "ให้โอวาทภิกษุณี": "Advising the bhikkhunīs", "เนรมิตด้วยฤทธิ์": "Creating by psychic power", "รักการศึกษา": "Loving study", "ผู้น่าเลื่อมใส": "Inspiring faith", "บวชด้วยศรัทธา": "Ordained through faith", "๑. บริบูรณ์ด้วยองค์ทักขิเณยยะ ๒. ถึงพร้อมด้วยอรณวิหารธรรม": "1. Complete with the qualities of one worthy of offerings 2. Endowed with the dwelling free from conflict", "จับสลากได้อันดับแรกตลอด": "Always drawing the first lot", "ชำนาญในการเข้าเตโชสมาบัติ": "Skilled in entering the fire attainment", "ชำนาญในการขยายความ": "Skilled in elaborating the meaning", "มีความสามารถทำให้ตระกูลเลื่อมใส": "Able to make families confident", "มีความเพียร": "Energetic", "มีชาติกำเนิดสูง": "Of high birth", "เชี่ยวชาญในปุพเพนิวาส": "Expert in recollecting past lives", "อภิญญา": "Higher knowledge", "ไม่มี": "None", "มีความเพียรมาก": "Very energetic", "เป็นที่รักของเทวดา": "Beloved of the devas", "ไม่มีโรค": "Free from illness"}
ETADAGGA_SQUEEZED = {k.replace(" ", ""): v for k, v in ETADAGGA.items()}
KNOWN_FIXED = {"-": "-", "--": "-", "-•": "-", "*": "*", "พ": "-"}


def _join(texts: list[str]) -> str:
    out = ""
    for text in texts:
        out += text[:-1] if out == "" and False else ""
    pieces = [t.rstrip() for t in texts]
    joined = ""
    for index, piece in enumerate(pieces):
        if piece.endswith("-") and index + 1 < len(pieces) and len(piece) > 1:
            joined += piece[:-1]
        else:
            joined += piece if not joined or joined.endswith(" ") or piece.startswith(("ปัจเจก", "พุทธะ")) else (" " + piece if False else piece)
            if index + 1 < len(pieces) and not piece.endswith("-"):
                joined += " " if not pieces[index + 1].startswith(("พุทธะ", "ปัจเจก")) else ""
    return joined.strip()


def translate_cell(column: int, texts: list[str]):
    """English for one cell from its Thai lines (None when the cell needs a name from the draft)."""
    joined = _join(texts)
    if re.fullmatch(r"(?:[”’“'\"»]+\s*)+", joined):
        return "”"
    if column == 3:
        joined = re.sub(r"^บุญ(?:กรรม|ธรรม)(?:นี้|น)\s*", "", joined).lstrip("-")  # the header text that runs into the first row
        if not joined.strip():
            return ""
    if column in (2, 4, 5):
        pieces = [x for x in joined.split() if not re.fullmatch(r"[”’“'\"»]+", x)]
        if pieces and len(pieces) != len(joined.split()):  # dittos mixed with a real entry: the entry stands
            joined = " ".join(pieces)
        joined = joined.lstrip("-") if len(joined) > 2 else joined
    squeezed = joined.replace(" ", "")
    star = "*" if joined.endswith("*") and len(joined) > 1 else ""
    core = joined.rstrip("*").strip()
    if joined in KNOWN_FIXED:
        return KNOWN_FIXED[joined]
    if joined in DITTO or re.fullmatch(r"[”’“'\"»]+", joined):
        return "”"
    if column == 0:
        return joined.translate(THAI_DIGITS)
    if column == 3:
        if joined == "พุทธสุญกัป":
            return "An aeon empty of Buddhas"
        match = re.fullmatch(r"([๐-๙,]+)\s*กัป(?:\s*\(หรือ\s*([๐-๙]+)\))?", joined)
        if match and match.group(2):
            return f"{match.group(1).translate(THAI_DIGITS)} aeons (or {match.group(2).translate(THAI_DIGITS)})"
        if match:
            return f"{match.group(1).translate(THAI_DIGITS)} aeons"
        if joined == "ภัทรกัป":
            return "Bhaddakappa (the fortunate aeon)"
        if joined.startswith("* ในบาลีอปทาน"):
            return "* Not stated in the Pāli Apadāna, but found in the Commentary on the Theras, part 1, page 330, in the story of Suhemantathera"
        if "อสงไ" in joined:
            return "1 asaṅkheyya and a hundred thousand aeons"
        return None
    if column == 2:
        if joined.startswith("*"):
            return "* The Burmese edition reads Anoma Paccekabuddha"
        return TYPES.get(core) or MORE_TYPES.get(core) or (MORE_TYPES.get(squeezed.split("”")[0]) if "”" in squeezed else None)
    if column == 4:
        if core in FIELDS:
            return FIELDS[core] + star
        match = re.fullmatch(r"(\S+?)(?:-?\s*)ปัจเจกพุทธะ|(\S+?)ปัจเจก", squeezed if "ปัจเจก" in squeezed else "x")
        for prefix, english in PACCEKA.items():
            if squeezed.rstrip("*").startswith(prefix) and ("ปัจเจก" in squeezed or squeezed.rstrip("*").rstrip("-") == prefix):
                return f"{english} Paccekabuddha{star}"
        return MORE_FIELDS.get(squeezed.rstrip("-").lstrip("-").replace("”", "")) or MORE_FIELDS.get(squeezed.split("”")[0])
    if column == 5:
        if squeezed.startswith("๑.บริบูรณ์ด้วย"):
            return ETADAGGA_SQUEEZED["๑.บริบูรณ์ด้วยองค์ทักขิเณยยะ๒.ถึงพร้อมด้วยอรณวิหารธรรม"]  # the cell runs on into the next row's band
        if squeezed.startswith("อรณวิหารธรรม"):
            return "-"
        texts_wo_dash = [t for t in texts if t.strip() not in {"-", "--", "-•"}]
        if texts_wo_dash and len(texts_wo_dash) != len(texts):
            squeezed = _join(texts_wo_dash).replace(" ", "")  # a stray dash is the next row's own cell
        return ETADAGGA_SQUEEZED.get(squeezed) or MORE_ETADAGGA.get(squeezed)
    return None


HEADERS = ["Number", "Name in the Apadāna", "Type of disciple", "Period of performing this meritorious deed", "Field of merit", "Etadagga (foremost position)", "Name appearing in other texts"]
TITLE = "Table Showing the Names and Qualifications of the Elders"
WIDTHS = [46, 128, 98, 104, 96, 142, 148]


def english_names(draft: str) -> list[str]:
    text = re.sub(r"(\S+) Thera\b", r"\1thera", draft)
    text = text.replace("Ānandathera", "Ānandatthera")  # the spelling of every other row
    names = [m.rstrip("*") for m in re.findall(r"[^\s,|]*ther[aīi]\*?(?=[\s,|.]|$)", text)]
    if names:
        return names
    found = [f"{m} Thera" for m in re.findall(r"([^\s,|]+) Elder\b", draft)]
    return found or [f"{m} Thera" for m in re.findall(r"\bElder ([^\s,|*]+)", draft)]


def _fold(text: str) -> str:
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if c.isalpha() and not unicodedata.combining(c))


def align_names(thai: list[str], english: list[str]):
    """The English names for the Thai names, dropping extra English names (the draft's notes) by a best match of sounds."""
    import difflib

    from translation_pdf import romanize_thai_name

    n, m = len(thai), len(english)
    if m < n:
        return None
    sim = [[difflib.SequenceMatcher(None, _fold(romanize_thai_name(t.rstrip("*"))), _fold(e)).ratio() for e in english] for t in thai]
    best = [[-1e9] * (m + 1) for _ in range(n + 1)]
    best[0] = [0.0] * (m + 1)
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            best[i][j] = max(best[i][j - 1], best[i - 1][j - 1] + sim[i - 1][j - 1])
    picked, j = [], m
    for i in range(n, 0, -1):
        while best[i][j] == best[i][j - 1] and j > i:
            j -= 1
        picked.append(english[j - 1])
        j -= 1
    return picked[::-1]


def build_page(pdf_path: Path, page: int, draft: str):
    """(title, subtitle, header cells, rows of seven English cells, notes, problems) for one table page."""
    titles, _head, rows = parse_page(pdf_path, page)
    problems: list[str] = []
    thai_names = []
    for r in rows:
        if "กลุ่ม" in _join(r.get(1, [""])):
            continue  # a group of bhikkhunīs, translated by rule, not a named elder
        thai_names.append(("n", r[1][0]))
        for text in r.get(6, []):
            if "เถร" in text:
                thai_names.append(("o", text))
    names = english_names(draft)
    if len(names) != len(thai_names):
        aligned = align_names([t for _kind, t in thai_names], names)
        if aligned is None:
            problems.append(f"{len(thai_names)} Thai names but {len(names)} English names")
            aligned = names + ["?"] * (len(thai_names) - len(names))
        names = aligned
    iterator = iter(names)
    out_rows, notes = [], []
    for r in rows:
        cells = [""] * 7
        for column, texts in sorted(r.items()):
            if column == 1 and "กลุ่ม" in _join(texts):
                group = _join(texts).replace(" ", "")
                number = re.search(r"[๐-๙,]+", group)
                words = "eighteen thousand" if "หมื่นแปดพัน" in group else "ten thousand" if "หนึ่งหมื่น" in group else (number.group(0).translate(THAI_DIGITS) if number else "")
                cells[1] = f"A group of {words} bhikkhunīs"
                continue
            if column == 1:
                cells[1] = next(iterator)
                continue
            if column == 6 and any("เถร" in t for t in texts):
                cells[6] = next(iterator)
                continue
            if column == 6 and _join(texts).startswith("ในคัมภีร์อื่น"):
                if _join(texts).rstrip().endswith("-"):
                    cells[6] = "-"
                continue  # the header text that runs into the first row
            if column == 6 and _join(texts) == "นารทะ":
                cells[6] = "Nārada"
                continue
            if column == 6 and _join(texts) == "โคตมพุทธะ":
                cells[6] = "Gotama Buddha"
                continue
            if column != 0 and all(len(t.strip()) <= 2 and t.strip() not in {"-", "”", "’’", "»"} for t in texts):
                continue  # a speck of the scan
            english = translate_cell(column, texts)
            if english is None:
                problems.append(f"cell {column}: {_join(texts)!r}")
                english = "?"
            if english.startswith("* ") and len(english) > 4:
                notes.append(english)
                english = ""
            cells[column] = english
        out_rows.append(cells)
    subtitle = ""
    for line in draft.splitlines():
        if re.match(r"^\d+\.\s+\S*[Vv]agga\b", line.strip()):
            subtitle = line.strip()
            break
    title = "Table Showing the Names and Qualifications of the Elder Nuns" if any("เถรี" in t for t in titles) else TITLE
    return title, subtitle, HEADERS, out_rows, notes, problems


def write_table_page(target: Path, title: str, subtitle: str, headers, rows, notes) -> None:
    """A landscape sheet: the table the Thai prints sideways, set upright with its borders."""
    from translation_pdf import _place, _text_height, bold_font_path, unicode_font_path

    font_file = unicode_font_path()
    doc = pymupdf.open()
    sheet = doc.new_page(width=842, height=595)
    sheet.insert_font(fontname="body", fontfile=str(font_file))
    sheet.insert_font(fontname="bold", fontfile=str(bold_font_path(font_file)))
    left = (842 - sum(WIDTHS)) / 2
    edges = [left]
    for width in WIDTHS:
        edges.append(edges[-1] + width)
    y = 34.0
    _place(sheet, pymupdf.Rect(36, y, 806, y + 16), title, "bold", 12, 1)
    y += 20
    if subtitle:
        _place(sheet, pymupdf.Rect(36, y, 806, y + 16), subtitle, "bold", 11, 1)
        y += 22
    size = 8.5

    def height_of(cells, font):
        return max([_text_height(text, width - 8, size, font, str(font_file)) if text else 0 for text, width in zip(cells, WIDTHS)] + [size + 4]) + 8

    def draw_row(cells, top, font):
        height = height_of(cells, font)
        for index, text in enumerate(cells):
            rect = pymupdf.Rect(edges[index] + 4, top + 4, edges[index + 1] - 4, top + height - 2)
            _place(sheet, rect, text, font, size, 1)
        sheet.draw_line(pymupdf.Point(edges[0], top + height), pymupdf.Point(edges[-1], top + height), width=0.6)
        return height

    top = y
    sheet.draw_line(pymupdf.Point(edges[0], top), pymupdf.Point(edges[-1], top), width=0.6)
    y += draw_row(headers, y, "bold")
    for cells in rows:
        y += draw_row(cells, y, "body")
    for x in edges:
        sheet.draw_line(pymupdf.Point(x, top), pymupdf.Point(x, y), width=0.6)
    for note in notes:
        y += 6
        _place(sheet, pymupdf.Rect(edges[0], y, edges[-1], y + 24), note, "body", size, 0)
        y += 14
    if y > 585:
        raise ValueError("The table does not fit on the sheet.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # the Thai prints this table sideways on an upright page: the landscape sheet is turned a quarter turn counter-clockwise
    turned = pymupdf.open()
    upright = turned.new_page(width=595, height=842)
    upright.show_pdf_page(upright.rect, doc, 0, rotate=90)
    doc.close()
    turned.save(target)
    turned.close()
