#include "mini_gpt/dataset_cli.hpp"
#include <iostream>
int main(int argc, char** argv) {
    try {
        auto args = mini_gpt::cli::collect_arguments(argc, argv);
        if (mini_gpt::cli::has(args, "--help")) {
            std::cout << "parquet_inspect --corpus file.parquet [--max-text-mb N]\n"
                         "Schema/footer only by default. With a budget, inspect a bounded article subset.\n";
            mini_gpt::print_dataset_help(std::cout); return 0;
        }
        mini_gpt::validate_dataset_arguments(args, {}, {"--corpus"});
        const auto path = mini_gpt::cli::required(args, "--corpus");
        auto input = mini_gpt::dataset_input(args, path);
        if (!input.parquet) throw std::invalid_argument("Expected Parquet input");
        auto info = mini_gpt::inspect_parquet(path);
        std::cout << "Rows=" << info.rows << " row_groups=" << info.row_groups << '\n';
        for (const auto& column : info.columns) std::cout << column.name << "\t" << column.type << '\n';
        if (mini_gpt::cli::has(args, "--max-text-mb")) {
            if (!input.articles.max_text_bytes) throw std::invalid_argument("Inspector requires a positive text budget");
            mini_gpt::print_article_stats(std::cout, mini_gpt::load_parquet_dataset(input.options, input.articles));
        }
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}
