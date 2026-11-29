import re


def format_table_rows(rows, context="", header_row=None):
    normalized = [
        [("" if value is None else str(value)).replace("\n", " / ").strip() for value in row]
        for row in rows
    ]
    normalized = [row for row in normalized if any(row)]
    if not normalized:
        return ""

    heading = " | ".join(part for part in (context.strip(),) if part)
    lines = [heading] if heading else []
    headers = None
    if header_row is not None and 0 <= header_row < len(normalized):
        candidate = normalized[header_row]
        if sum(bool(value) for value in candidate) >= 2:
            headers = normalized.pop(header_row)
            label_line = "Columns: " + " | ".join(value for value in headers if value)
            lines.append(f"{heading} | {label_line}" if heading else label_line)

    for row in normalized:
        if headers:
            labeled = [
                f"{headers[index] if index < len(headers) and headers[index] else f'Column {index + 1}'}: {value}"
                for index, value in enumerate(row)
                if value
            ]
            values = " | ".join(labeled)
        else:
            values = " | ".join(value for value in row if value)
        if values:
            lines.append(f"{heading} | {values}" if heading else values)
    return "\n".join(lines)


_CUTOFF_ROUND = re.compile(r"\bRound\s*[- ]?\s*(I{1,3}|IV|\d+)\b", re.I)
_CUTOFF_VALUE = re.compile(r"(?<![\w.])(?:\d[\d,]*|_)(?![\w.])")
_CUTOFF_PERCENTILE = re.compile(r"\((\d+(?:\.\d+)?)\)")


def parse_cutoff_table_layout(layout_text, schema=None, academic_year=None, page_number=None):
    """Rebuild spatially aligned PDF cutoff rows without losing their headers."""
    lines = (layout_text or "").splitlines()
    header_index = next(
        (
            index for index, line in enumerate(lines)
            if re.search(r"\bCategory\b", line, re.I) and _CUTOFF_ROUND.search(line)
        ),
        None,
    )

    if header_index is not None:
        branch_index = next(
            (
                index for index, line in enumerate(lines[:header_index])
                if re.match(r"\s*Branch\b", line, re.I)
            ),
            None,
        )
        if branch_index is not None:
            branch_line = lines[branch_index]
            separators = list(re.finditer(r"\s{5,}", branch_line))
            spans = []
            cursor = 0
            for separator in separators + [None]:
                end = separator.start() if separator else len(branch_line)
                raw = branch_line[cursor:end]
                label = raw.strip()
                if label and label.casefold() != "branch":
                    start = cursor + len(raw) - len(raw.lstrip())
                    spans.append((label, (start + start + len(label)) / 2))
                cursor = separator.end() if separator else len(branch_line)
            branches = [label for label, _ in spans]
            round_values = [
                match.group(1).upper()
                for match in _CUTOFF_ROUND.finditer(lines[header_index])
            ]
            rounds_by_branch = len(round_values) // len(branches) if branches else 0
            valid_rounds = rounds_by_branch > 0 and len(round_values) == len(branches) * rounds_by_branch
            if valid_rounds:
                first_rounds = round_values[:rounds_by_branch]
                valid_rounds = all(
                    round_values[offset:offset + rounds_by_branch] == first_rounds
                    for offset in range(0, len(round_values), rounds_by_branch)
                )
            if len(branches) == len(round_values) // max(1, rounds_by_branch) and valid_rounds:
                for continuation in lines[branch_index + 1:header_index]:
                    if not re.fullmatch(r"\s*\([^()]{2,}\)\s*", continuation):
                        continue
                    position = re.search(r"\S", continuation)
                    if not position or not spans:
                        continue
                    nearest = min(
                        range(len(spans)),
                        key=lambda index: abs(spans[index][1] - position.start()),
                    )
                    branches[nearest] += " " + continuation.strip()
                schema = {"branches": branches, "rounds": first_rounds}

    if not schema or not schema.get("branches") or not schema.get("rounds"):
        return "", schema

    expected_cells = len(schema["branches"]) * len(schema["rounds"])
    data_start = header_index + 1 if header_index is not None else 0
    title = next(
        (
            " ".join(line.split())
            for line in lines[:data_start or len(lines)]
            if re.search(r"cut.?off", line, re.I)
        ),
        schema.get("title", ""),
    )
    if title:
        schema["title"] = title
    records = []
    for index in range(data_start, len(lines)):
        category_match = re.match(r"\s*([A-Za-z][A-Za-z0-9._/-]*)\s+(.*\S)\s*$", lines[index])
        if not category_match:
            continue
        remainder = category_match.group(2)
        rank_matches = list(_CUTOFF_VALUE.finditer(remainder))
        residue = _CUTOFF_VALUE.sub("", remainder)
        if len(rank_matches) != expected_cells or residue.strip():
            continue

        rank_centers = [
            category_match.start(2) + (match.start() + match.end()) / 2
            for match in rank_matches
        ]
        nearest_spacing = min(
            (
                rank_centers[position + 1] - rank_centers[position]
                for position in range(len(rank_centers) - 1)
            ),
            default=12.0,
        )
        percentiles = {}
        for following in lines[index + 1:index + 4]:
            matches = list(_CUTOFF_PERCENTILE.finditer(following))
            if not matches or not re.fullmatch(r"\s*(?:\(\d+(?:\.\d+)?\)\s*)+", following):
                continue
            mapped = {}
            for match in matches:
                center = (match.start() + match.end()) / 2
                column = min(
                    range(len(rank_centers)),
                    key=lambda position: abs(rank_centers[position] - center),
                )
                if abs(rank_centers[column] - center) > max(4.0, nearest_spacing * 0.35):
                    mapped = {}
                    break
                if column in mapped:
                    mapped = {}
                    break
                mapped[column] = match.group(1)
            percentiles = mapped
            break

        for column, rank_match in enumerate(rank_matches):
            rank = rank_match.group(0)
            percentile = percentiles.get(column)
            if rank == "_" and percentile is None:
                continue
            branch_index = column // len(schema["rounds"])
            round_index = column % len(schema["rounds"])
            fields = [
                "PCCOE cutoff table row",
                f"Academic year: {academic_year or 'not stated'}",
                f"Table title: {title or 'not stated'}",
                f"Branch: {schema['branches'][branch_index]}",
                f"Category: {category_match.group(1)}",
                f"CAP round: {schema['rounds'][round_index]}",
                f"Cutoff rank: {rank if rank != '_' else 'not listed'}",
                f"Percentile: {percentile or 'not listed'}",
            ]
            if page_number is not None:
                fields.append(f"PDF page: {page_number}")
            records.append(" | ".join(fields))

    return "\n".join(records), schema
