"""Read CLINC150 and build the within-domain and held-out domain splits."""

import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


@dataclass(frozen=True)
class Sample:
    id: str
    text: str
    intent: str
    domain: str

    @property
    def text_key(self) -> str:
        return " ".join(unicodedata.normalize("NFKC", self.text).lower().split())


def load_clinc(directory: Path, dataset: dict, *, download: bool = False) -> list[Sample]:
    """Verify local files or fetch missing files from the pinned official revision."""
    base = f"https://raw.githubusercontent.com/clinc/oos-eval/{dataset['revision']}/data"

    def read(name):
        path = directory / name
        if path.is_file():
            raw = path.read_bytes()
        elif download:
            with urlopen(f"{base}/{name}", timeout=30) as response:
                raw = response.read()
        else:
            raise FileNotFoundError(f"找不到 {path}，請放入官方資料或加上 --download。")
        if sha256(raw).hexdigest() != dataset["sha256"][name]:
            raise ValueError(f"{path} 的 SHA-256 與設定不符，請檢查資料版本。")
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return json.loads(raw)

    domains = read("domains.json")
    raw = read("data_full.json")
    mapping = {intent: domain for domain, intents in domains.items() for intent in intents}
    rows = [
        Sample(f"{part}:{i}", text, intent, mapping[intent])
        for part in ("train", "val", "test")
        for i, (text, intent) in enumerate(raw[part])
    ]
    if (
        len(domains) != 10
        or any(len(v) != 15 for v in domains.values())
        or len(mapping) != 150
        or Counter(r.intent for r in rows) != {intent: 150 for intent in mapping}
    ):
        raise ValueError("CLINC150 應有 10 個領域，每個領域 15 種意圖，每種意圖 150 句。")
    return rows


def demo_samples(held_out: dict) -> list[Sample]:
    """Small, deterministic, synthetic two-intent domains for offline smoke tests."""
    domains = sorted({d for group in held_out.values() for d in group})
    rows = []
    for domain in domains:
        for action in ("schedule", "cancel"):
            for i in range(18):
                prefix = ("please", "can you", "help me")[i % 3]
                text = f"{prefix} {action} my {domain} request number {i}"
                rows.append(Sample(f"demo:{len(rows)}", text, f"{domain}_{action}", domain))
    return rows


def sample_hash(seed: int, sample_id: str) -> bytes:
    return sha256(f"{seed}|{sample_id}".encode()).digest()


def stratified_ids(rows: list[Sample], eligible: set[str], count: int, seed: int) -> set[str]:
    """Check every intent, including those with no eligible rows."""
    groups = defaultdict(list)
    for row in rows:
        group = groups[row.intent]
        if row.id in eligible:
            group.append(row.id)
    selected = set()
    for intent, ids in groups.items():
        if len(ids) < count or count < 1:
            raise ValueError(f"{intent} 需要 {count} 筆，符合條件的樣本有 {len(ids)} 筆。")
        ids.sort(key=lambda key: sample_hash(seed, key))
        selected.update(ids[:count])
    return selected


def split_samples(rows: list[Sample], name: str, cfg: dict) -> tuple[list[Sample], list[Sample]]:
    if name == "A":
        counts = Counter(r.text_key for r in rows)
        unique = {r.id for r in rows if counts[r.text_key] == 1}
        ids = stratified_ids(rows, unique, cfg["test_per_intent"], cfg["test_seed"])
        test = [r for r in rows if r.id in ids]
    else:
        held_out = set(cfg["held_out"][name])
        test = [r for r in rows if r.domain in held_out]
        if len(held_out) != 3 or {r.domain for r in test} != held_out:
            raise ValueError(f"{name} 必須保留三個有效的 Domain。")

    # Excluding test text keys also drops copies from other domains in B2/B3.
    test_keys = {r.text_key for r in test}
    train = [r for r in rows if r.text_key not in test_keys]
    if not train or not test or {r.id for r in train} & {r.id for r in test}:
        raise ValueError(f"{name} 的切分為空或樣本 ID 重疊。")
    if name != "A" and {r.intent for r in train} & {r.intent for r in test}:
        raise ValueError(f"{name} 的訓練和測試意圖重疊。")
    return train, test
