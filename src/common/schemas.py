from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_file: str
    doc_type: str
    as_on_date: str
    location: str
    fund: str = ""

    def to_payload(self) -> dict:
        return asdict(self)
