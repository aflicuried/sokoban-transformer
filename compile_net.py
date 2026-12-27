"""Compile the exported affine, ReLU and attention operations to C++17.

No import of the model builder. Constants, layer sizes, cache addresses
and projections all come from model.json and model.npz.
"""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import numpy as np
from net import HERE, MODEL, load


def literal(x):
    return repr(float(x))


def array(values):
    return "Row<%d>{%s}" % (len(values), ", ".join(map(literal, values)))


def put(line):
    lines.append(line)


def affine(w, names):
    assert len(names) == w.shape[0]-1
    result = []
    for col in w.T:
        terms = [literal(col[-1])] if col[-1] else []
        for i in np.flatnonzero(col[:-1]):
            a, x = col[i], names[i]
            terms.append(x if a == 1 else f"({literal(a)}*{x})")
        result.append(" + ".join(terms) or "0.")
    return result


def refs(name, width):
    return [f"{name}[{i}]" for i in range(width)]


def func(name, weights):
    n, m = weights.shape
    put(f"inline Row<{m}> {name}(const Row<{n-1}>& x) {{")
    put("    return {" + ", ".join(affine(weights, refs("x", n-1))) + "};\n}")


def emit_stack(prefix, ops, width, w):
    heads = [op for op in ops if op["op"] == "attention"]
    for head in heads:
        tag = head["name"]
        for suffix in ("_k", "_v"):
            func("proj_"+tag+suffix, w[tag+suffix])
    put(f"struct {prefix} {{")
    for head in heads:
        tag = head["name"]
        dk, dv = w[tag+"_k"].shape[1], w[tag+"_v"].shape[1]
        if dk == 2 and tag+"_null" not in w:
            causal = "true" if head["bank"] == "past" else "false"
            put(f"    Line<{dv},{causal}> {tag};")
        else:
            null = array(w[tag+"_null"])
            put(f"    Point<{dk-2},{dv}> {tag}{{{null}}};")
    for bank in ("self", "input", "past"):
        selected = [h["name"] for h in heads if h["bank"] == bank]
        if not selected:
            continue
        dim = w[selected[0]+"_k"].shape[0]-1
        put(f"    void add_{bank}(const Row<{dim}>& x) {{")
        for tag in selected:
            put(f"        {tag}.add(proj_{tag}_k(x), proj_{tag}_v(x));")
        put("    }")
    put("    std::vector<size_t> sizes() const {return {" +
        ", ".join(h["name"]+".size()" for h in heads) + "};}")
    put(f"    Row<{width}> step(const Row<{width}>& x) const {{")
    inputs = refs("x", width)
    for op in ops:
        tag = op["name"]
        if op["op"] == "attention":
            q = affine(w[tag+"_q"], inputs)
            put(f"        auto h_{tag} = {tag}.read({{" + ", ".join(q) + "});")
            inputs += refs("h_"+tag, w[tag+"_v"].shape[1])
        elif op["op"] in ("linear", "relu"):
            out = affine(w[tag], inputs)
            inputs = []
            for j, expr in enumerate(out):
                if op["op"] == "relu":
                    expr = f"std::max(0., {expr})"
                dest = f"s_{tag}_{j}"
                put(f"        const F {dest} = {expr};")
                inputs.append(dest)
        else:
            raise ValueError(op)
    assert len(inputs) == width
    put("        return {" + ", ".join(inputs) + "};\n    }\n};")


def export(cfg, w):
    global lines
    lines = []
    put('#include "indexed.hpp"')
    put(f'constexpr char alphabet[] = "{cfg["alphabet"]}";')
    put('constexpr const char* labels[] = {' + ', '.join(f'"{a}"' for a in cfg["labels"]) + '};')
    put(f'constexpr int repetitions = {cfg["repeats"]}, budget = {cfg["limit"]};')
    put(f'constexpr int length_in = {len(w["position"])}, channels = {w["position"].shape[1]};')
    for key in ("position", "characters"):
        put(f"constexpr Row<channels> {key}[] = {{")
        for row in w[key]:
            put("    " + array(row) + ",")
        put("};")
    put("constexpr auto initial = " + array(w["initial"]) + ";")
    func("output", w["readout"])
    emit_stack("Encoder", cfg["encoder"], w["position"].shape[1], w)
    emit_stack("Decoder", cfg["decoder"], len(w["initial"]), w)
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=HERE/"build")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    header = args.out/"compiled.hpp"
    header.write_text(export(*load(args.model)))
    cmd = [os.getenv("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
           "-I", str(HERE), "-I", str(args.out), str(HERE/"run.cpp"), "-o", str(args.out/"run")]
    subprocess.run(cmd, check=True)
    print("compiled.hpp sha256", hashlib.sha256(header.read_bytes()).hexdigest())
