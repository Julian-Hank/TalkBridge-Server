import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

DICT_DIR = Path(__file__).parent / "dict_data"
SEP = " | "

def lookup(word: str, src: str, tgt: str, max_results: int = 3) -> str | None:
    """Beste Übersetzungen eines Einzelworts oder None, wenn nichts gefunden."""
    conn = _connect(src, tgt)
    if conn is None:
        return None
    with closing(conn):
        # Reihenfolge: wie eingegeben, klein, groß (deutsche Nomen)
        for candidate in dict.fromkeys((word, word.lower(), word.capitalize())):
            row = conn.execute(
                "SELECT * FROM simple_translation WHERE written_rep = ?",
                (candidate,),
            ).fetchone()
            if row:
                return ",".join(row[1].split(SEP)[:max_results])
    return None

def _connect(src: str, tgt: str) -> sqlite3.Connection | None:
    path = DICT_DIR / f"{src}-{tgt}.sqlite3"
    if not path.exists():
        return None
    # neue Verbindung pro Aufruf: vermeidet sqlite3-Thread-Probleme, ist billig
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


# @lru_cache(maxsize=4)
# def get_all_words(src: str, tgt: str) -> dict[str, str]:
#     conn = _connect(src, tgt)
#     if conn is None:
#         return {}
#     with closing(conn):
#         rows = conn.execute("SELECT * FROM simple_translation").fetchall()
#     return {
#         row[0]: row[1]
#         for row in rows
#         if row[3] is not None and not row[0].startswith("#")
#     }
    
    
if __name__ == "__main__":
    pass
    # Testaufrufe
    # print(lookup("perfekt", "de", "en"))
    # print(lookup("perfect", "en", "de"))
# print(get_all_words("en", "de"))

# print(lookup("perfekt", "de", "en").split(",")[0])