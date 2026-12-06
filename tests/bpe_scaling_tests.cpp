#include "mini_gpt/bpe_tokenizer.hpp"
#include <algorithm>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>

namespace {
using mini_gpt::BPETokenizer;
using Id = BPETokenizer::TokenId;
using Merge = BPETokenizer::Merge;
void check(bool value) { if (!value) throw std::runtime_error("BPE reference mismatch"); }
std::vector<Id> bytes(const std::string& s) { std::vector<Id> out; for (unsigned char c : s) out.push_back(c); return out; }
void apply(std::vector<Id>& sequence, Merge merge, Id id) {
    std::vector<Id> out;
    for (std::size_t i = 0; i < sequence.size(); ++i) {
        if (i + 1 < sequence.size() && sequence[i] == merge.left && sequence[i+1] == merge.right) { out.push_back(id); ++i; }
        else out.push_back(sequence[i]);
    }
    sequence = std::move(out);
}
std::vector<Merge> reference(const std::vector<std::string>& segments, std::size_t limit) {
    std::vector<std::vector<Id>> sequences; for (const auto& s : segments) sequences.push_back(bytes(s));
    std::vector<Merge> merges;
    while (260 + merges.size() < limit) {
        std::map<std::pair<Id,Id>, std::uint64_t> counts;
        for (const auto& s : sequences) for (std::size_t i=1; i<s.size(); ++i) ++counts[{s[i-1],s[i]}];
        if (counts.empty()) break;
        auto best = counts.begin(); for (auto i=std::next(best); i!=counts.end(); ++i) if (i->second > best->second) best=i;
        Merge merge{best->first.first,best->first.second};
        merges.push_back(merge); for (auto& s : sequences) apply(s,merge,static_cast<Id>(259+merges.size()));
    }
    return merges;
}
std::vector<Id> reference_encode(const std::string& text, const std::vector<Merge>& merges) {
    auto sequence = bytes(text);
    for (std::size_t rank=0; rank<merges.size(); ++rank) apply(sequence,merges[rank],static_cast<Id>(260+rank));
    return sequence;
}
void run() {
    std::mt19937 generator(123);
    for (int run=0; run<80; ++run) {
        std::vector<std::string> segments{"aaaaaaa", "abababa", "aaaaaaa", "", "ñ español <|user|> literal"};
        std::string random;
        for (int i=0; i<700; ++i) random += static_cast<char>(generator() % (run%2 ? 7 : 256));
        segments.push_back(random); segments.push_back(random.substr(0,350));
        BPETokenizer tokenizer(330);
        tokenizer.train_segments(segments);
        check(tokenizer.merges() == reference(segments,330));
        for (const auto& text : segments) {
            auto ids = tokenizer.encode_text(text);
            check(ids == reference_encode(text,tokenizer.merges()));
            check(tokenizer.decode(ids) == text);
        }
    }
    std::string large; for (int i=0; i<40000; ++i) large += static_cast<char>(generator()%256);
    std::vector<Merge> previous;
    for (auto size : {4096,8192,16384}) {
        BPETokenizer tokenizer(size); tokenizer.train_segments(std::vector<std::string>{large});
        check(tokenizer.vocab_size() == size && tokenizer.merges().size() == size-260);
        check(std::equal(previous.begin(), previous.end(), tokenizer.merges().begin()));
        check(tokenizer.decode(tokenizer.encode_text(large)) == large);
        previous = tokenizer.merges();
    }
    std::cout << "BPE incremental/reference equivalence (80 corpora), encoder equivalence, 4096/8192/16384 vocabularies passed\n";
}
}
int main() { try { run(); } catch (const std::exception& e) { std::cerr << e.what(); return 1; } }
