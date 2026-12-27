// Batch CLI: one flat input per line. The only loop termination signals
// are output labels and the fixed token budget.
#include "compiled.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

static std::ofstream trace;
template<size_t D> void dump(const Row<D>& h) {
    trace.write(reinterpret_cast<const char*>(h.data()), D*sizeof(F));
}

void predict(const std::string& input, int limit) {
    auto start = std::chrono::steady_clock::now();
    require(input.size() == length_in, "input length");
    std::array<Row<channels>, length_in> x;
    for (int i=0; i<length_in; ++i) {
        auto ptr = std::strchr(alphabet, input[i]);
        require(ptr && *ptr, "unknown symbol");
        for (int j=0; j<channels; ++j)
            x[i][j] = characters[ptr-alphabet][j] + position[i][j];
    }
    for (int t=0; t<repetitions; ++t) {
        Encoder encoder;
        for (const auto& row:x) encoder.add_self(row);
        for (auto& row:x) row = encoder.step(row);
    }
    Decoder decoder;
    for (const auto& row:x) {
        if (trace.is_open()) dump(row);
        decoder.add_input(row);
    }
    auto h = initial;
    std::string result, stop = "LIMIT";
    int steps=0;
    while (steps < limit) {
        decoder.add_past(h);
        h = decoder.step(h);
        ++steps;
        if (trace.is_open()) dump(h);
        const auto logits = output(h);
        auto idx = std::max_element(logits.begin(), logits.end()) - logits.begin();
        const char* token = labels[idx];
        if (token[0] == 0) continue;
        if (!std::strcmp(token, "EOS") || !std::strcmp(token, "FAIL")) {
            stop = token;
            break;
        }
        result += token;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout << stop << '\t' << result << '\t' << steps << '\t' << sec;
    for (auto n: decoder.sizes()) std::cout << '\t' << n;
    std::cout << std::endl;
}

int main(int argc, char** argv) try {
    int limit = budget;
    for (int i=1; i<argc; i+=2) {
        require(i+1 < argc, "missing argument");
        std::string key = argv[i];
        if (key == "--trace") {
            trace.open(argv[i+1], std::ios::binary);
            require(trace.is_open(), "trace could not be opened");
        } else if (key == "--limit") {
            limit = std::stoi(argv[i+1]);
            require(0 < limit && limit <= budget, "limit outside budget");
        } else throw std::runtime_error("unknown argument");
    }
    std::string s;
    while (std::getline(std::cin, s)) predict(s, limit);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
}
