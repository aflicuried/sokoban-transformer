"""Handmade boards for unit checks. '#' pads the outer board."""
def board(*lines):
    assert len(lines) <= 8 and all(len(line) <= 8 for line in lines)
    inner = ["#" + line.ljust(8, "#") + "#" for line in lines]
    return "#"*10 + "".join(inner) + "#"*10*(9-len(inner))


CASES = {
    "done": board("@ ****"),
    "one": board("@$.#***"),
    "blocked": board("@#$#***.", "########"),
    "walk": board("  $.#***", "@  "),
    "switch": board("   . . ", "   $ $ ", "   @   ", "  **  "),
    "vertical": board("@$ . ***", "        "),
    "corridor": board("    .", " @  $", ". $  ", "     ", "**###"),
}
