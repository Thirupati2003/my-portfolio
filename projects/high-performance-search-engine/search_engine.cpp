// In-memory inverted-index search engine with BM25 ranking.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Document { int id; std::string text; };
class SearchEngine {
    std::vector<Document> docs;
    std::unordered_map<std::string, std::unordered_map<int, int>> postings;
    std::unordered_map<int, int> lengths;
    double avg_len = 0.0;
    static constexpr double K1 = 1.5, B = 0.75;

    static std::vector<std::string> tokenize(const std::string& text) {
        std::vector<std::string> out;
        std::string token;
        for (unsigned char c : text) {
            if (std::isalnum(c)) token += static_cast<char>(std::tolower(c));
            else if (!token.empty()) { out.push_back(token); token.clear(); }
        }
        if (!token.empty()) out.push_back(token);
        return out;
    }
public:
    void add_document(int id, const std::string& text) {
        auto tokens = tokenize(text);
        lengths[id] = static_cast<int>(tokens.size());
        docs.push_back({id, text});
        for (const auto& term : tokens) ++postings[term][id];
        int total = 0;
        for (const auto& d : docs) total += lengths[d.id];
        avg_len = docs.empty() ? 0.0 : static_cast<double>(total) / docs.size();
    }

    std::vector<std::pair<int, double>> search(const std::string& query, int limit = 5) const {
        std::unordered_map<int, double> scores;
        const int n = static_cast<int>(docs.size());
        for (const auto& term : tokenize(query)) {
            auto it = postings.find(term);
            if (it == postings.end()) continue;
            const double df = static_cast<double>(it->second.size());
            const double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));
            for (const auto& [doc_id, tf_int] : it->second) {
                const double tf = tf_int;
                const double dl = lengths.at(doc_id);
                const double norm = tf + K1 * (1.0 - B + B * dl / std::max(1.0, avg_len));
                scores[doc_id] += idf * (tf * (K1 + 1.0)) / norm;
            }
        }
        std::vector<std::pair<int, double>> ranked(scores.begin(), scores.end());
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) {
            return a.second == b.second ? a.first < b.first : a.second > b.second;
        });
        if (static_cast<int>(ranked.size()) > limit) ranked.resize(limit);
        return ranked;
    }
    const std::string& text_for(int id) const {
        for (const auto& d : docs) if (d.id == id) return d.text;
        throw std::out_of_range("Unknown document id");
    }
};

int main() {
    SearchEngine engine;
    engine.add_document(1, "C++ systems programming and low latency trading infrastructure");
    engine.add_document(2, "Neural networks learn patterns through gradient descent");
    engine.add_document(3, "Search engines use inverted indexes and ranking algorithms");
    engine.add_document(4, "Low latency search uses efficient data structures and indexing");
    std::cout << "Query> ";
    std::string query;
    std::getline(std::cin, query);
    for (const auto& [id, score] : engine.search(query)) {
        std::cout << id << " | " << score << " | " << engine.text_for(id) << '\n';
    }
}
