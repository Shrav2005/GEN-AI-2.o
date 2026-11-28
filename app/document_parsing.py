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
                f"{headers[index] or f'Column {index + 1}'}: {value}"
                for index, value in enumerate(row)
                if value
            ]
            values = " | ".join(labeled)
        else:
            values = " | ".join(value for value in row if value)
        if values:
            lines.append(f"{heading} | {values}" if heading else values)
    return "\n".join(lines)
