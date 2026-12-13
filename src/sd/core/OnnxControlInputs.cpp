#include "OnnxControlInputs.hpp"
#include "ProtoWire.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <map>
#include <tuple>

// Field numbers used:
//   ModelProto        7  graph
//   GraphProto        1  node, 5 initializer (TensorProto), 11 input (ValueInfoProto),
//                     13 value_info
//   NodeProto         1  input, 2 output, 3 name, 4 op_type
//   ValueInfoProto    1  name, 2 type (TypeProto)
//   TypeProto         1  tensor_type (TypeProto.Tensor)
//   TypeProto.Tensor  1  elem_type, 2 shape (TensorShapeProto)
//   TensorShapeProto  1  dim (repeated Dimension)
//   Dimension         2  dim_param
//   TensorProto       1  dims, 2 data_type, 8 name, 9 raw_data
namespace sd {

namespace {

using namespace protowire;

constexpr int kFloat32 = 1;
constexpr int kFloat16 = 10;

struct Node {
    std::vector<std::string> inputs;
    std::string              name, opType;
};

Node readNode(const char* d, std::size_t begin, std::size_t end) {
    Node n;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (f.wire == 2) {
            std::string text(d + f.body, f.end - f.body);
            if      (f.number == 1) n.inputs.push_back(std::move(text));
            else if (f.number == 3) n.name   = std::move(text);
            else if (f.number == 4) n.opType = std::move(text);
        }
        pos = f.end;
    }
    return n;
}

// "/unet/up_blocks.<block>/Concat" or ".../Concat_<k>" → {block, k}.
std::optional<std::pair<int, int>> upBlockConcat(const std::string& name) {
    static const std::string prefix = "/unet/up_blocks.";
    static const std::string middle = "/Concat";
    if (name.compare(0, prefix.size(), prefix) != 0) return std::nullopt;
    std::size_t pos = prefix.size();
    const auto number = [&](int& out) {
        const std::size_t start = pos;
        long v = 0;
        while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos])) && pos - start < 6)
            v = v * 10 + (name[pos++] - '0');
        out = static_cast<int>(v);
        return pos > start;
    };
    int block = 0, k = 0;
    if (!number(block)) return std::nullopt;
    if (name.compare(pos, middle.size(), middle) != 0) return std::nullopt;
    pos += middle.size();
    if (pos == name.size()) return std::make_pair(block, 0);
    if (name[pos] != '_') return std::nullopt;
    ++pos;
    if (!number(k) || pos != name.size()) return std::nullopt;
    return std::make_pair(block, k);
}

// ValueInfoProto → {name, elem_type} (0 when it is not a tensor).
std::pair<std::string, int> readValueInfo(const char* d, std::size_t begin, std::size_t end) {
    std::string name;
    int elem = 0;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (f.number == 1 && f.wire == 2) name.assign(d + f.body, f.end - f.body);
        if (f.number == 2 && f.wire == 2) {                       // TypeProto
            for (std::size_t p2 = f.body; p2 < f.end;) {
                const Field t = readField(d, p2, f.end);
                if (t.number == 1 && t.wire == 2) {               // TypeProto.Tensor
                    for (std::size_t p3 = t.body; p3 < t.end;) {
                        const Field e = readField(d, p3, t.end);
                        if (e.number == 1 && e.wire == 0) {
                            std::size_t v = e.body;
                            elem = static_cast<int>(readVarint(d, v, e.end));
                        }
                        p3 = e.end;
                    }
                }
                p2 = t.end;
            }
        }
        pos = f.end;
    }
    return {name, elem};
}

// One correction: `input` is added to `tensor`, and the nodes `readers` read
// the sum instead of the tensor.
struct Correction {
    std::string      tensor, input;
    std::vector<std::size_t> readers;   // node indexes, ascending
    std::string sum() const { return tensor + "/controlled"; }
};

Bytes addNode(const Correction& c) {
    Bytes n;
    writeLenField(n, 1, c.tensor);
    writeLenField(n, 1, c.input);
    writeLenField(n, 2, c.sum());
    writeLenField(n, 3, "/controlnet/" + c.input + "/Add");
    writeLenField(n, 4, "Add");
    return n;
}

// The input: a 4-dimension tensor of the UNet's type, every dimension free.
Bytes inputInfo(const std::string& name, int elem) {
    Bytes shape;
    for (const char* suffix : {"_batch", "_channels", "_height", "_width"}) {
        Bytes dim;
        writeLenField(dim, 2, name + suffix);
        writeLenField(shape, 1, dim);
    }
    Bytes tensor;
    writeVarintField(tensor, 1, static_cast<std::uint64_t>(elem));
    writeLenField(tensor, 2, shape);
    Bytes type;
    writeLenField(type, 1, tensor);
    Bytes info;
    writeLenField(info, 1, name);
    writeLenField(info, 2, type);
    return info;
}

// Its default: one zero, of shape [1,1,1,1] (it broadcasts in the Add).
Bytes zeroInitializer(const std::string& name, int elem) {
    Bytes t;
    for (int i = 0; i < 4; ++i) writeVarintField(t, 1, 1);
    writeVarintField(t, 2, static_cast<std::uint64_t>(elem));
    writeLenField(t, 8, name);
    writeLenField(t, 9, Bytes(elem == kFloat16 ? 2 : 4, '\0'));
    return t;
}

// The node with each input named `from` renamed (one pair per correction).
Bytes renameInputs(const char* d, std::size_t begin, std::size_t end,
                   const std::vector<const Correction*>& corrections) {
    Bytes out;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        bool renamed = false;
        if (f.number == 1 && f.wire == 2) {
            const std::string name(d + f.body, f.end - f.body);
            for (const Correction* c : corrections)
                if (name == c->tensor) { writeLenField(out, 1, c->sum()); renamed = true; break; }
        }
        if (!renamed) out.append(d + f.begin, f.end - f.begin);
        pos = f.end;
    }
    return out;
}

bool editGraph(const char* d, std::size_t begin, std::size_t end, Bytes& out) {
    // ── What is there ──
    std::vector<Node> nodes;
    int elem = 0;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (f.number == 1 && f.wire == 2) nodes.push_back(readNode(d, f.body, f.end));
        if (f.number == 11 && f.wire == 2) {
            const auto [name, type] = readValueInfo(d, f.body, f.end);
            if (name == "latent") elem = type;
            if (name == kControlMidInputName) return false;   // already there
        }
        pos = f.end;
    }
    if (elem != kFloat32 && elem != kFloat16) return false;

    // ── Where the corrections go ──
    std::vector<std::tuple<int, int, std::size_t>> concats;   // block, k, node index
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].opType != "Concat") continue;
        if (const auto at = upBlockConcat(nodes[i].name)) {
            if (nodes[i].inputs.size() != 2) return false;
            concats.emplace_back(at->first, at->second, i);
        }
    }
    if (concats.empty()) return false;
    std::sort(concats.begin(), concats.end());

    // The up blocks read the skip connections last made first: the residual
    // of the Concat number k (in block order) is total - 1 - k.
    const std::size_t total = concats.size();
    std::vector<Correction> corrections(total + 1);
    for (std::size_t k = 0; k < total; ++k) {
        const std::size_t node = std::get<2>(concats[k]);
        const std::size_t residual = total - 1 - k;
        corrections[residual] = {nodes[node].inputs[1], controlDownInputName(static_cast<int>(residual)), {node}};
    }
    Correction& mid = corrections[total];
    mid.tensor = nodes[std::get<2>(concats.front())].inputs[0];
    mid.input  = kControlMidInputName;
    for (std::size_t i = 0; i < nodes.size(); ++i)
        if (std::find(nodes[i].inputs.begin(), nodes[i].inputs.end(), mid.tensor) != nodes[i].inputs.end())
            mid.readers.push_back(i);
    // Each tensor is corrected once: two corrections of one tensor would mean
    // the structure is not the one this was written for.
    for (std::size_t a = 0; a < corrections.size(); ++a)
        for (std::size_t b = a + 1; b < corrections.size(); ++b)
            if (corrections[a].tensor == corrections[b].tensor) return false;

    std::map<std::size_t, std::vector<const Correction*>> addBefore, readBy;
    for (const Correction& c : corrections) {
        addBefore[c.readers.front()].push_back(&c);
        for (const std::size_t r : c.readers) readBy[r].push_back(&c);
    }

    // ── The graph again, with them ──
    std::size_t index = 0;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        pos = f.end;
        if (f.number == 13 && f.wire == 2) continue;
        if (f.number == 1 && f.wire == 2) {
            const std::size_t i = index++;
            if (const auto it = addBefore.find(i); it != addBefore.end())
                for (const Correction* c : it->second) writeLenField(out, 1, addNode(*c));
            if (const auto it = readBy.find(i); it != readBy.end()) {
                writeLenField(out, 1, renameInputs(d, f.body, f.end, it->second));
                continue;
            }
        }
        out.append(d + f.begin, f.end - f.begin);
    }
    for (const Correction& c : corrections) {
        writeLenField(out, 11, inputInfo(c.input, elem));
        writeLenField(out, 5, zeroInitializer(c.input, elem));
    }
    return true;
}

} // namespace

std::optional<std::vector<char>> addControlInputs(const std::vector<char>& onnxBytes) {
    try {
        const char* d = onnxBytes.data();
        Bytes out;
        out.reserve(onnxBytes.size() + 4096);
        const bool done = rewriteNth(d, 0, onnxBytes.size(), 7, 0,
            [&](std::size_t b, std::size_t e, Bytes& o) { return editGraph(d, b, e, o); }, out);
        if (!done) return std::nullopt;
        return std::vector<char>(out.begin(), out.end());
    } catch (const std::exception&) {
        // Not a graph the wire reader follows: no edited copy, the caller
        // says what it does without one.
        return std::nullopt;
    }
}

} // namespace sd
