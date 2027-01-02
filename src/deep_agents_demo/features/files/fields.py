"""Word fields that fetch content from outside the file, removed before a delivery.

A field is an instruction Word runs while it shows the document. A few of them load
something from a path: ``INCLUDEPICTURE "\\\\server\\share\\a.png"`` fetches a picture, and
opening a ``\\\\server`` path makes Windows log in to that machine with the user's account,
which can leak their login hash. ``INCLUDETEXT``, ``LINK`` and ``IMPORT`` load from a path
too, and ``DDE``/``DDEAUTO`` start another program.

Word keeps what each field last showed (its result), so the field is taken out and its
result kept: the document looks the same and fetches nothing. Only the instruction, the
field markers and runs left empty are removed; every other part is copied as it was.
"""
import io
import re
import zipfile
from typing import Any

from lxml import etree

WORD = {"http://schemas.openxmlformats.org/wordprocessingml/2006/main",  # transitional
        "http://purl.oclc.org/ooxml/wordprocessingml/main"}  # strict
RELATIONSHIPS = {"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                 "http://purl.oclc.org/ooxml/officeDocument/relationships"}
OUTSIDE = re.compile(r"\s*(INCLUDEPICTURE|INCLUDETEXT|LINK|DDEAUTO|DDE|IMPORT)\b", re.IGNORECASE)
MAX_PART = 64 * 1024 * 1024  # one part read to look for fields
MAX_TOTAL = 512 * 1024 * 1024  # all parts read, or copied when the file is rebuilt


def _local(element) -> str | None:
    """The element's name if it is a WordprocessingML element, else None."""
    if not isinstance(element.tag, str):
        return None  # a comment or processing instruction
    name = etree.QName(element)
    return name.localname if name.namespace in WORD else None


def _attribute(element, name: str) -> str:
    return element.get(f"{{{etree.QName(element).namespace}}}{name}", "")


def _remove(element) -> None:
    """Take ``element`` out, and its run too when nothing but run properties is left."""
    parent = element.getparent()
    if parent is None:
        return
    parent.remove(element)
    if _local(parent) == "r" and all(_local(child) == "rPr" for child in parent):
        if parent.getparent() is not None:
            parent.getparent().remove(parent)


def _strip_part(root) -> list[str]:
    """Remove the outside fields from one part's tree; the kinds removed, in order."""
    removed = []
    for simple in [e for e in root.iter() if _local(e) == "fldSimple"]:
        found = OUTSIDE.match(_attribute(simple, "instr"))
        if found and simple.getparent() is not None:
            parent, at = simple.getparent(), simple.getparent().index(simple)
            for offset, child in enumerate(list(simple)):
                parent.insert(at + offset, child)  # the result stays where the field was
            parent.remove(simple)
            removed.append(found.group(1).upper())
    # Complex fields: begin, instruction (instrText, maybe split, maybe with nested fields),
    # separate, result, end. Markers and instructions in document order:
    tokens = [e for e in root.iter() if _local(e) in ("fldChar", "instrText")]
    open_fields: list[dict[str, Any]] = []
    outside: list[Any] = []
    for index, token in enumerate(tokens):
        if _local(token) == "instrText":
            if open_fields and open_fields[-1]["separate"] is None:
                open_fields[-1]["text"].append(token.text or "")
            continue
        kind = _attribute(token, "fldCharType")
        if kind == "begin":
            open_fields.append({"begin": index, "separate": None, "text": []})
        elif kind == "separate" and open_fields:
            open_fields[-1]["separate"] = index
        elif kind == "end" and open_fields:
            field = open_fields.pop()
            found = OUTSIDE.match("".join(field["text"]))
            if found:
                outside.append((field, index, found.group(1).upper()))
    if any(OUTSIDE.match("".join(field["text"])) for field in open_fields):
        raise ValueError("a field that loads an outside file never ends")
    for field, end, kind in outside:
        stop = field["separate"] if field["separate"] is not None else end
        for token in [*tokens[field["begin"]:stop + 1], tokens[end]]:  # its result stays
            _remove(token)
        removed.append(kind)
    return removed


def _parse(raw: bytes):
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
    try:
        tree = etree.parse(io.BytesIO(raw), parser)
    except etree.XMLSyntaxError as error:
        raise ValueError(f"a part isn't readable XML ({error})") from None
    if tree.docinfo.doctype:
        raise ValueError("a part has a DOCTYPE, which Word documents never have")
    return tree


def _may_hold_fields(raw: bytes) -> bool:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]:
        return True  # UTF-16: the names aren't plain bytes, so parse it
    # A DOCTYPE could hide a field in an entity; parsing it refuses it.
    return b"instrText" in raw or b"fldSimple" in raw or b"<!DOCTYPE" in raw


def _outside_pictures(rels_tree) -> set[str]:
    """The ids of a part's relationships to pictures outside the file."""
    found = set()
    for relationship in rels_tree.getroot():
        if (isinstance(relationship.tag, str) and etree.QName(relationship).localname == "Relationship"
                and relationship.get("TargetMode", "Internal") != "Internal"
                and relationship.get("Type", "").rstrip("/").rsplit("/", 1)[-1] == "image"):
            found.add(relationship.get("Id"))
    return found


def _unlink_pictures(root, outside: set[str]) -> tuple[int, set[str]]:
    """Drop the link (r:link, r:href) of every picture that also has an embedded copy (r:embed,
    r:id), as Word stores an INCLUDEPICTURE picture: it keeps showing the copy. A picture that
    is only linked keeps its link (the delivery is then refused). Returns how many links were
    dropped and the outside ids still used."""
    dropped, used = 0, set()
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        ids = {etree.QName(key).localname: (key, value) for key, value in element.attrib.items()
               if etree.QName(key).namespace in RELATIONSHIPS}
        embedded = "embed" in ids or "id" in ids
        for local in ("link", "href"):
            if local in ids and ids[local][1] in outside:
                if embedded:
                    del element.attrib[ids[local][0]]
                    dropped += 1
                else:
                    used.add(ids[local][1])
        used.update(value for local, (_key, value) in ids.items() if local not in ("link", "href")
                    and value in outside)
    return dropped, used


def _rels_name(part: str) -> str:
    folder, _slash, name = part.rpartition("/")
    return f"{folder}/_rels/{name}.rels"


def _read(archive, name: str, budget: int) -> bytes:
    with archive.open(name) as part:
        raw = part.read(MAX_PART + 1)
    if len(raw) > MAX_PART or len(raw) > budget:
        raise ValueError(f"{name} is too large to check for fields")
    return raw


def _serialize(tree) -> bytes:
    return etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=tree.docinfo.standalone)


def strip_outside_fields(data: bytes) -> tuple[bytes, list[str]]:
    """``data`` (a .docx) without its outside fields and picture links, and the kinds removed.
    With none, the same bytes come back. ValueError when a part can't be read or is too
    large to check."""
    changed, removed, budget = {}, [], MAX_TOTAL
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        for info in archive.infolist():
            if not (info.filename.startswith("word/") and info.filename.endswith(".xml")):
                continue
            raw = _read(archive, info.filename, budget)
            budget -= len(raw)
            rels_name, rels_tree, outside = _rels_name(info.filename), None, set()
            if rels_name in names:
                rels_raw = _read(archive, rels_name, budget)
                budget -= len(rels_raw)
                if b"External" in rels_raw or b"\x00" in rels_raw[:200]:
                    rels_tree = _parse(rels_raw)
                    outside = _outside_pictures(rels_tree)
            if not (_may_hold_fields(raw) or outside):
                continue
            tree = _parse(raw)
            kinds = _strip_part(tree.getroot())
            dropped, used = _unlink_pictures(tree.getroot(), outside) if outside else (0, set())
            kinds += ["linked picture"] * dropped
            if dropped and rels_tree is not None:
                for relationship in list(rels_tree.getroot()):
                    if relationship.get("Id") in outside - used:
                        rels_tree.getroot().remove(relationship)
                changed[rels_name] = _serialize(rels_tree)
            if kinds:
                removed += kinds
                changed[info.filename] = _serialize(tree)
        if not changed:
            return data, []
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as rebuilt:
            for info in archive.infolist():
                if info.filename in changed:
                    rebuilt.writestr(info, changed[info.filename], compress_type=zipfile.ZIP_DEFLATED)
                    continue
                with archive.open(info) as source, rebuilt.open(info, "w") as target:
                    copied = _copy(source, target, budget)
                budget -= copied
    return out.getvalue(), removed


def _copy(source, target, budget: int) -> int:
    """Copy one part, refusing past ``budget`` bytes (a part that inflates without end)."""
    copied = 0
    while chunk := source.read(1 << 20):
        copied += len(chunk)
        if copied > budget:
            raise ValueError("the document is too large to rebuild")
        target.write(chunk)
    return copied
