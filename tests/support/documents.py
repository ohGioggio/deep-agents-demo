"""Made-up PDF and Word files, and the base case of the send_file tests."""
import io
import json
import struct
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from support.agents import SEEN, ToolRecordingModel

from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.features.files.feature import files_feature
from deep_agents_demo.persistence.chats import thread_id
from deep_agents_demo.persistence.outputs import OutputStore

def _xref(entries):
    """A classic cross-reference table for {number: offset}."""
    rows = [b"%010d 00000 n \n" % entries[n] if n in entries else b"0000000000 65535 f \n"
            for n in range(1, max(entries) + 1)]
    return b"xref\n0 %d\n0000000000 65535 f \n" % (max(entries) + 1) + b"".join(rows)


def pdf_file(objects: dict, packed: bool = False, trailer: bytes = b"") -> bytes:
    """A complete PDF of ``objects`` {number: body}; object 1 is the catalog. ``packed``: every
    object that is no stream goes into one object stream, found through an xref stream."""
    out, offsets = bytearray(b"%PDF-1.5\n"), {}

    def add(number, body):
        offsets[number] = len(out)
        out.extend(b"%d 0 obj\n" % number + body + b"\nendobj\n")

    inside = [n for n, body in objects.items() if packed and b"endstream" not in body]
    for number, body in objects.items():
        if number not in inside:
            add(number, body)
    size = max(objects) + 1
    if not packed:
        at = len(out)
        out.extend(_xref(offsets) + b"trailer\n<</Size %d/Root 1 0 R%s>>\nstartxref\n%d\n%%%%EOF" % (size, trailer, at))
        return bytes(out)
    head, body = [], bytearray()
    for number in inside:
        head.append(b"%d %d " % (number, len(body)))
        body.extend(objects[number] + b"\n")
    head = b"".join(head)
    content = zlib.compress(head + bytes(body))
    add(size, b"<</Type/ObjStm/N %d/First %d/Filter/FlateDecode/Length %d>>stream\n" % (len(inside), len(head), len(content))
        + content + b"\nendstream")
    at = offsets[size + 1] = len(out)
    rows = b"".join(struct.pack(">BIH", 2, size, inside.index(n)) if n in inside
                    else struct.pack(">BIH", 1, offsets[n], 0) if n in offsets
                    else struct.pack(">BIH", 0, 0, 65535) for n in range(size + 2))
    out.extend(b"%d 0 obj\n<</Type/XRef/Size %d/Root 1 0 R%s/W[1 4 2]/Length %d>>stream\n"
               % (size + 1, size + 2, trailer, len(rows)) + rows + b"\nendstream\nendobj\nstartxref\n%d\n%%%%EOF" % at)
    return bytes(out)


def document(catalog: bytes = b"", page: bytes = b"", objects: dict | None = None, packed: bool = False,
             trailer: bytes = b"") -> bytes:
    """A one-page PDF: extra entries for the catalog and the page, more objects from number 4."""
    return pdf_file({1: b"<</Type/Catalog/Pages 2 0 R" + catalog + b">>",
                     2: b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
                     3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]" + page + b">>",
                     **(objects or {})}, packed, trailer)


def stream(content: bytes, head: bytes = b"") -> bytes:
    """A stream object's body."""
    return b"<<" + head + b"/Length %d>>stream\n" % len(content) + content + b"\nendstream"


PDF = document()


def thread_chat(user):
    """A chat_of reading the chat from the run's thread id (the second item of the JSON pair)."""
    def chat_of():
        try:
            return json.loads(get_config()["configurable"]["thread_id"])[1]
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError):
            return None
    return chat_of


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
HEAD = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:document xmlns:w="{W}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        f'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" mc:Ignorable="w14"><w:body>')
TAIL = "</w:body></w:document>"


def complex_field(*instructions, result="RESULT"):
    """A field as Word writes it: begin, the instruction (maybe split over runs), separate,
    the result, end."""
    parts = ['<w:r><w:fldChar w:fldCharType="begin"/></w:r>']
    parts += [f'<w:r><w:instrText xml:space="preserve">{i}</w:instrText></w:r>' for i in instructions]
    parts += ['<w:r><w:fldChar w:fldCharType="separate"/></w:r>', result, '<w:r><w:fldChar w:fldCharType="end"/></w:r>']
    return "".join(parts)


def docx(body, **parts):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", HEAD + body + TAIL)
        archive.writestr("word/media/image1.png", b"\x89PNG not really")
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class FilesBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        self.store = OutputStore(self.root / "outputs")
        self.backend = FilesystemBackend(root_dir=str(self.workspace), virtual_mode=True)
        SEEN.clear()

    def run_turn(self, *responses, backend=None, user="alice", thread=None, chat_of=None):
        features = [files_feature(backend or self.backend, self.store, user, chat_of=chat_of or thread_chat(user))]
        model = ToolRecordingModel(responses=[*responses, AIMessage(content="done")])
        agent = build_agent(model, InMemorySaver(), self.backend, features)
        config = {"configurable": {"thread_id": thread or thread_id("alice", "parks")}}
        result = agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config)
        return [m for m in result["messages"] if m.type == "tool" and m.name == "send_file"]
