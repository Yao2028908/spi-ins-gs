#!/usr/bin/env python3
"""
repack_linux.py — replace one payload entry in a SPGSSFX1 self-extracting Linux bundle.

The base bundle layout (produced by the historical studio packer):
    [ static ELF stub 0 .. payload_off ]
    [ XZ-compressed payload, payload_off .. payload_off+payload_size ]
    [ trailer: b'SPGSSFX1' + u64 payload_off + u64 payload_size ]

The XZ payload decompresses to a serialized entry stream:
    u32 name_len | name(utf8) | u32 mode | u64 size | raw bytes ...

This script keeps the stub byte-for-byte, keeps every other entry byte-for-byte,
and only swaps the data of the named entry (default: igs-native).  It then re-xz
the payload and rewrites the trailer with the new offset/size.

Usage:
    repack_linux.py --base BASE.run --entry igs-native --new NEW_BIN --out OUT.run
"""
import argparse
import lzma
import struct
import sys

MAGIC = b"SPGSSFX1"


def parse_base(data: bytes):
    m = data.rfind(MAGIC)
    if m < 0:
        sys.exit("error: SPGSSFX1 trailer not found (not a spgs-studio bundle)")
    off, size = struct.unpack("<QQ", data[m + 8 : m + 24])
    stub = data[:off]
    payload = data[off : off + size]
    return stub, payload, m


def read_entries(raw: bytes):
    entries = []  # (name, mode, data)
    o = 0
    while o < len(raw):
        (nl,) = struct.unpack("<I", raw[o : o + 4]); o += 4
        name = raw[o : o + nl].decode(); o += nl
        (mode,) = struct.unpack("<I", raw[o : o + 4]); o += 4
        (sz,) = struct.unpack("<Q", raw[o : o + 8]); o += 8
        data = raw[o : o + sz]; o += sz
        entries.append((name, mode, data))
    return entries


def serialize(entries) -> bytes:
    out = bytearray()
    for name, mode, data in entries:
        nb = name.encode()
        out += struct.pack("<I", len(nb)) + nb
        out += struct.pack("<I", mode)
        out += struct.pack("<Q", len(data)) + data
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--entry", default="igs-native")
    ap.add_argument("--new", required=True, help="replacement binary/data for the entry")
    ap.add_argument("--out", required=True)
    ap.add_argument("--xz-preset", type=int, default=6)
    a = ap.parse_args()

    base = open(a.base, "rb").read()
    stub, payload, _ = parse_base(base)
    raw = lzma.decompress(payload, format=lzma.FORMAT_AUTO)
    entries = read_entries(raw)

    new_data = open(a.new, "rb").read()
    replaced = False
    for i, (name, mode, data) in enumerate(entries):
        if name == a.entry:
            entries[i] = (name, mode, new_data)
            replaced = True
            print(f"replaced entry {name}: {len(data):,} -> {len(new_data):,} bytes (mode {mode:o})")
            break
    if not replaced:
        sys.exit(f"error: entry {a.entry!r} not found in base bundle")

    new_raw = serialize(entries)
    new_payload = lzma.compress(new_raw, format=lzma.FORMAT_XZ, preset=a.xz_preset)

    off = len(stub)
    out = stub + new_payload + MAGIC + struct.pack("<QQ", off, len(new_payload))
    open(a.out, "wb").write(out)
    print(f"wrote {a.out}: {len(out):,} bytes (stub {off:,}, payload {len(new_payload):,})")


if __name__ == "__main__":
    main()
