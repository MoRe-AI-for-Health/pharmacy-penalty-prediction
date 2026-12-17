"""
Handles the OTHER translation problem: not "what do we call things
internally" (features.py/scoring.py, frozen, never renamed), but "what
does a brand-new incoming order file call things," which is out of our
control and can be Swedish, English, or a mix, depending on what system
exported it.

Grounded in a real file, not guessed: FinalProcess and the app both expect
clean, English, standardized columns (OrderedQty, BPack, ProductID_std,
PharmacyID, OrderDate...). But the RAW files Kronans actually sends look
like `data_raw/2026 03. Fakturaunderlag...xlsx`, whose real columns are:
Kund, Kundnamn, Vnr, Beskrivning, Kvantitet, Handl, Order No, Datum,
Brytsparr. Every new incoming file needs to pass through this mapping
BEFORE it reaches features.py, so the rest of the app never has to think
about Swedish headers at all.
"""
import pandas as pd

# Raw header (as Kronans exports it) -> internal standardized name.
# Confirmed against a real file: data_raw/2026 03. Fakturaunderlag
# brytsparr manuella order samt EDI Kronans.xlsx (checked 2026-08-15).
RAW_COLUMN_MAP = {
    "Kund": "PharmacyID",
    "Kundnamn": "PharmacyName",
    "Vnr": "ProductID_raw",       # needs PID standardization after this, see features.py
    "Beskrivning": "ProductName",
    "Kvantitet": "OrderedQty",
    "Datum": "OrderDate",
    "Order No": "OrderNr",
    # "Handl" intentionally left unmapped: meaning not confirmed (possibly
    # "Handlaggare" / handler-processed-by). Flagged loud below rather than
    # silently dropped or guessed.
}

# Matched by prefix, not exact string: the real source file has this
# header's Swedish letter (a) stored as a corrupted Unicode replacement
# character (confirmed 2026-08-15, verified in the raw xlsx itself, not a
# display bug), so the exact spelling can't be trusted across exports.
# "Brytsp" survives the corruption and is distinctive enough to match on.
RAW_COLUMN_PREFIX_MAP = {
    "brytsp": "break_block_flag_raw",  # Kronans's own flag, kept but not used as the model's bb_rule_flag
}


def normalize_incoming_orders(raw_df, column_map=None, prefix_map=None, strict=True):
    """Rename a freshly-received order file's columns to the internal
    standard names, so nothing downstream ever has to know the file was
    Swedish, or that Kronans's own export sometimes has a corrupted
    character in one header.

    strict=True (default): raise if the file contains columns we don't
    recognize, rather than silently ignoring them, since an unrecognized
    column is either a new field worth mapping or a sign the source
    system's export format changed and something upstream might be wrong.
    """
    column_map = column_map or RAW_COLUMN_MAP
    prefix_map = prefix_map if prefix_map is not None else RAW_COLUMN_PREFIX_MAP

    rename_map = {}
    unknown = []
    for col in raw_df.columns:
        if col in column_map:
            rename_map[col] = column_map[col]
            continue
        matched = False
        for prefix, target in prefix_map.items():
            if str(col).lower().startswith(prefix):
                rename_map[col] = target
                matched = True
                break
        if not matched:
            unknown.append(col)

    if strict and unknown:
        raise ValueError(
            f"Unrecognized columns in incoming file, not in RAW_COLUMN_MAP: {unknown}. "
            "Add them to core/ingest.py's RAW_COLUMN_MAP (confirm meaning with Sam first, "
            "don't guess), or pass strict=False to ignore them."
        )
    return raw_df.rename(columns=rename_map)
