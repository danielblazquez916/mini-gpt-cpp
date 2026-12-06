#include "mini_gpt/adamw.hpp"
#include "mini_gpt/bpe_tokenizer.hpp"
#include "mini_gpt/cli.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/data_loader.hpp"
#include "mini_gpt/gpt.hpp"
#include "mini_gpt/training_state.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/conversation.hpp"
#include "mini_gpt/validation.hpp"
#include "mini_gpt/training_batch.hpp"
#include "mini_gpt/training_step.hpp"
#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#include "mini_gpt/cuda/memory.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <sstream>
#include <limits>
#include <set>

namespace {

using mini_gpt::AdamW;
using mini_gpt::AdamWConfig;
using mini_gpt::BPETokenizer;
using mini_gpt::GPT;
using mini_gpt::Tensor;
using mini_gpt::TextDataLoader;
using mini_gpt::TrainingState;

volatile std::sig_atomic_t stop_requested = 0;

void handle_interrupt(int) {
    stop_requested = 1;
}

struct CheckpointPaths {
    std::filesystem::path model;
    std::filesystem::path optimizer;
    std::filesystem::path state;
};

CheckpointPaths derived_paths(const std::filesystem::path& model) {
    const auto parent = model.parent_path();
    const auto stem = model.stem().string();
    const auto extension = model.extension().string();
    return CheckpointPaths{
        model,
        parent / (stem + "_adamw" + extension),
        model.string() + ".data"};
}

CheckpointPaths next_paths(const std::filesystem::path& resume) {
    const auto parent = resume.parent_path();
    const auto stem = resume.stem().string();
    const auto extension = resume.extension().string();
    return derived_paths(parent / (stem + "_next" + extension));
}

std::string normalized_path(const std::filesystem::path& path) {
    return std::filesystem::absolute(path).lexically_normal().string();
}
std::string precise(double value) {
    std::ostringstream out; out << std::setprecision(17) << value; return out.str();
}

void print_help() {
    std::cout
        << "gpt_train - Entrena o reanuda un GPT\n\n"
        << "Desde cero:\n"
        << "  gpt_train --corpus <ruta> --tokenizer <bpe> [opciones]\n"
        << "Reanudar:\n"
        << "  gpt_train --resume <checkpoint> --steps <N> [opciones]\n\n"
        << "Datos:\n"
        << "  --corpus <ruta>          Corpus UTF-8\n"
        << "  --tokenizer <ruta>       Vocabulario BPE\n"
        << "  --resume <ruta>          Checkpoint a continuar\n"
        << "  --init-from <ruta>       Solo pesos preentrenados; AdamW y muestreo nuevos\n"
        << "                           --steps 0 guarda/verifica la nueva etapa sin entrenar\n"
        << "  --show-data-examples <N> Mostrar hasta 10 ejemplos y comprobar máscaras\n"
        << "  --steps <N>              Pasos adicionales (defecto: 20)\n"
        << "  --batch-size <N>         Tamaño de batch (defecto: 2)\n"
        << "  --context-length <N>     Tokens por secuencia (defecto: 128)\n"
        << "  --change-context-length <N>  Transición explícita al reanudar; reinicia muestreo\n"
        << "                           Permite --steps 0 para guardar sin actualizar pesos\n"
        << "  --seed <N>               Semilla de datos (defecto: 42)\n\n"
        << "Arquitectura, solo desde cero:\n"
        << "  --embedding-dim <N>      Defecto: 256\n"
        << "  --num-heads <N>          Defecto: 4\n"
        << "  --num-layers <N>         Defecto: 4\n"
        << "  --mlp-hidden-dim <N>     Defecto: 1024\n"
        << "  --max-seq-len <N>        Defecto: 128; máximo: 256\n\n"
        << "Optimización:\n"
        << "  --lr <x>                 Desde cero: 0.0003; al reanudar sustituye el valor guardado\n"
        << "                           Sin --lr al reanudar se conserva el del checkpoint\n"
        << "  --beta1 <x>              Defecto: 0.9\n"
        << "  --beta2 <x>              Defecto: 0.999\n"
        << "  --epsilon <x>            Defecto: 1e-8\n"
        << "  --weight-decay <x>       Defecto: 0.01\n"
        << "  --clip <x>               Norma global máxima (defecto: 1.0)\n\n"
        << "Registro y checkpoints:\n"
        << "  --save-every <N>         Guardar cada N pasos; 0 desactiva (defecto: 50)\n"
        << "  --eval-every <N>         Evaluar cada N pasos; 0 desactiva (defecto: 10)\n"
        << "  --validation-samples <N> Secuencias por evaluación (defecto: 16)\n"
        << "  --validation-mode <m>    distributed (defecto) o sequential (prefijo histórico)\n"
        << "  --validation-seed <N>    Semilla independiente de evaluación (defecto: 42)\n"
        << "  --validation-manifest <ruta>  Crear o reutilizar ventanas identificadas\n"
        << "  --eval-only              Evaluar --resume sin entrenar ni guardar checkpoints\n"
        << "  --validation-repeats <N> Repeticiones en --eval-only (defecto: 1)\n"
        << "  --log-every <N>          Registrar cada N pasos (defecto: 1)\n"
        << "  --output-model <ruta>    Modelo de salida\n"
        << "  --output-optimizer <ruta> Estado AdamW de salida\n"
        << "  --output-state <ruta>    Estado de datos de salida\n"
        << "  --optimizer <ruta>       AdamW de entrada al reanudar\n"
        << "  --overwrite             Autoriza sobrescribir salidas\n"
        << "  --gradient-accumulation-steps <N> Microbatches per AdamW update (default 1)\n"
        << "  --batch-layout padded|trimmed|packed --window-overlap <tokens> --length-bucket <windows>\n"
        << "  --reset-window-sampler  Explicit transition for overlap or bucketing on resume\n"
        << "  --lr-schedule constant|cosine --warmup-steps <N> --decay-steps <N> --min-lr <rate>\n"
        << "  --restart-lr-schedule  Explicitly start a new schedule on resume\n"
        << "  --cuda-engine reference|fp32|tf32|fp16 --loss-scale <x>\n"
        << "  --help                  Muestra esta ayuda\n\n"
        << "Por defecto no se sobrescribe el checkpoint de entrada: se crea *_next.bin.\n"
        << "Ctrl+C guarda un checkpoint recuperable.\n";
    mini_gpt::print_dataset_help(std::cout);
}

struct EvaluationCounts {
    std::size_t windows = 0, supervised = 0, excluded = 0, padding = 0;
    std::size_t articles = 0, regions = 0, total_regions = 0;
};
void print_evaluation_counts(const EvaluationCounts& counts) {
    std::cout << "  Validation windows=" << counts.windows << " supervised_tokens=" << counts.supervised
              << " excluded_tokens=" << counts.excluded << " padding_tokens=" << counts.padding
              << " articles=" << counts.articles << " regions=" << counts.regions << '/' << counts.total_regions << '\n' << std::flush;
}
double evaluate_subset(const TextDataLoader& loader, GPT& model,
    const mini_gpt::ValidationManifest& manifest, const mini_gpt::ValidationCatalog& catalog, EvaluationCounts& counts) {
    counts = {};
    counts.articles = manifest.articles;
    counts.regions = manifest.represented_regions;
    counts.total_regions = catalog.regions;
    double loss_sum = 0.0;
    std::size_t tokens = 0;
    for (std::size_t offset = 0; offset < manifest.windows.size(); offset += loader.batch_size()) {
        const auto size = std::min(loader.batch_size(), manifest.windows.size() - offset);
        const auto batch = loader.validation_batch(std::span(manifest.windows).subspan(offset, size));
        const Tensor logits = model.forward(batch.inputs, batch.batch_size, batch.seq_len);
        const float loss = mini_gpt::cross_entropy(logits, batch.targets, batch.mask);
        loss_sum += static_cast<double>(loss) * batch.supervised_tokens;
        tokens += batch.supervised_tokens;
        counts.windows += batch.batch_size;
        counts.supervised += batch.supervised_tokens;
        counts.excluded += batch.inputs.size() - batch.supervised_tokens;
        counts.padding += batch.inputs.size() - batch.real_tokens;
    }
    if (tokens == 0) {
        throw std::runtime_error("No hay muestras de validación disponibles");
    }
    return loss_sum / tokens;
}

void report_conversation_tokens(const char* split, const std::vector<mini_gpt::TokenizedConversation>& records,
    bool assistant_only, std::size_t context_length) {
    std::size_t tokens=0,supervised=0,long_paths=0,maximum=0;
    for(const auto& record:records) {
        bool assistant=false;
        tokens+=record.ids.size();maximum=std::max(maximum,record.ids.size());long_paths+=record.ids.size()>context_length+1;
        for(std::size_t i=0;i<record.ids.size();++i) {
            const auto id=record.ids[i];bool expected=true;
            if(id==BPETokenizer::user_id || id==BPETokenizer::assistant_id) {
                assistant=id==BPETokenizer::assistant_id;expected=!assistant_only;
            } else if(id==BPETokenizer::end_id) {expected=true;}
            else {expected=!assistant_only || assistant;if(id==BPETokenizer::eot_id)assistant=false;}
            if(record.supervision[i] != static_cast<std::uint8_t>(expected))
                throw std::logic_error("Conversation role/target supervision mismatch");
            if(i!=0)supervised+=record.supervision[i];
        }
    }
    std::cout<<"Encoded "<<split<<" token_ids="<<tokens<<" supervised_targets="<<supervised
        <<" excluded_targets="<<tokens-records.size()-supervised
        <<" paths_over_context="<<long_paths<<" max_path_tokens="<<maximum<<" masks_verified=1\n"<<std::flush;
}
void show_conversation_examples(const BPETokenizer& tokenizer,const std::vector<mini_gpt::Conversation>& records,
    const std::vector<mini_gpt::TokenizedConversation>& encoded,std::size_t count) {
    std::set<std::string> groups;std::size_t shown=0;
    for(std::size_t i=0;i<records.size() && shown<count;++i) {
        const auto& c=records[i];if(!groups.insert(c.group_id.empty()?c.id:c.group_id).second)continue;
        std::cout<<"Data example "<<++shown<<" tree="<<c.group_id<<" conversation="<<c.id<<" turns="<<c.messages.size()<<"\n  Path:";
        for(std::size_t j=0;j<c.messages.size();++j)std::cout<<' '<<(c.messages[j].role==mini_gpt::MessageRole::assistant?"assistant":"user")
            <<':'<<(c.message_ids.empty()?std::to_string(j):c.message_ids[j]);
        const auto text=tokenizer.decode(encoded[i].ids);
        std::cout<<"\n  Framed tokens:\n";
        if(text.size()<=8192)std::cout<<text;
        else {
            std::size_t end=7936,start=text.size()-256;
            while(end>0 && (static_cast<unsigned char>(text[end])&0xc0)==0x80)--end;
            while(start<text.size() && (static_cast<unsigned char>(text[start])&0xc0)==0x80)++start;
            std::cout<<text.substr(0,end)<<"\n[display truncated; complete data retained]\n"<<text.substr(start);
        }
        std::cout<<"\nEnd data example\n"<<std::flush;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto args = mini_gpt::cli::collect_arguments(argc, argv);
        if (mini_gpt::cli::has(args, "--help")) {
            print_help();
            return 0;
        }
        mini_gpt::validate_dataset_arguments(
            args,
            {"--help", "--overwrite", "--eval-only", "--reset-window-sampler", "--restart-lr-schedule"},
            {"--corpus", "--tokenizer", "--resume", "--init-from", "--show-data-examples", "--steps", "--batch-size",
             "--context-length", "--change-context-length", "--seed", "--embedding-dim", "--num-heads",
             "--num-layers", "--mlp-hidden-dim", "--max-seq-len", "--lr", "--beta1",
             "--beta2", "--epsilon", "--weight-decay", "--clip", "--save-every",
             "--eval-every", "--validation-samples", "--log-every", "--output-model",
             "--output-optimizer", "--output-state", "--optimizer", "--state", "--validation-mode",
             "--validation-seed", "--validation-manifest", "--validation-repeats",
             "--gradient-accumulation-steps", "--batch-layout", "--window-overlap", "--length-bucket",
             "--cuda-engine", "--loss-scale", "--lr-schedule", "--warmup-steps", "--decay-steps", "--min-lr"});

        // Capture user intent before restoring any defaults from checkpoint metadata.
        const bool explicit_loss_scale = mini_gpt::cli::has(args, "--loss-scale");
        const bool explicit_learning_rate = mini_gpt::cli::has(args, "--lr");
        const bool reset_sampler = mini_gpt::cli::has(args, "--reset-window-sampler");
        const bool restart_schedule = mini_gpt::cli::has(args, "--restart-lr-schedule");
        const bool explicit_schedule = mini_gpt::cli::has(args, "--lr-schedule") ||
            mini_gpt::cli::has(args, "--warmup-steps") || mini_gpt::cli::has(args, "--decay-steps") ||
            mini_gpt::cli::has(args, "--min-lr");
        const auto setup_start = std::chrono::steady_clock::now();
        const bool change_context = mini_gpt::cli::has(args, "--change-context-length");
        if (change_context && mini_gpt::cli::has(args, "--context-length"))
            throw std::invalid_argument("Use only --change-context-length when changing a resumed context");
        const bool explicit_manifest = mini_gpt::cli::has(args, "--validation-manifest");
        const bool explicit_selection = mini_gpt::cli::has(args, "--validation-mode") ||
            mini_gpt::cli::has(args, "--validation-seed") || mini_gpt::cli::has(args, "--validation-samples");
        const bool evaluate_only = mini_gpt::cli::has(args, "--eval-only");
        const std::string resume = mini_gpt::cli::value(args, "--resume", "");
        const bool is_resume = !resume.empty();
        const std::string init_from=mini_gpt::cli::value(args,"--init-from","");
        const bool initialize_pretrained=!init_from.empty();
        if(initialize_pretrained && (is_resume || mini_gpt::cli::has(args,"--optimizer") || mini_gpt::cli::has(args,"--state")))
            throw std::invalid_argument("--init-from cannot be combined with --resume, --optimizer or --state");
        std::optional<TrainingState> initialization_state;
        if(initialize_pretrained) {
            mini_gpt::cli::require_input_file(init_from);
            mini_gpt::cli::require_input_file(init_from+".data");
            initialization_state=mini_gpt::load_training_state(init_from+".data");
            const auto& config=initialization_state->configuration;
            if(!config.contains("model_fingerprint") || !config.contains("tokenizer_fingerprint") ||
                mini_gpt::file_fingerprint(init_from)!=config.at("model_fingerprint"))
                throw std::invalid_argument("Pretrained checkpoint identity/tokenizer metadata missing or incompatible");
            for(const auto* option:{"--embedding-dim","--num-heads","--num-layers","--mlp-hidden-dim","--max-seq-len"})
                if(mini_gpt::cli::has(args,option))throw std::invalid_argument("--init-from fixes architecture from the checkpoint");
            if(!mini_gpt::cli::has(args,"--context-length") && config.contains("--context-length")) {
                args.push_back("--context-length");args.push_back(config.at("--context-length"));
            }
        }
        if (evaluate_only && !is_resume) throw std::invalid_argument("--eval-only requires --resume");
        if (change_context && !is_resume) throw std::invalid_argument("--change-context-length requires --resume");
        if (reset_sampler && (!is_resume || evaluate_only || change_context))
            throw std::invalid_argument("--reset-window-sampler requires a training resume with unchanged context length");
        if (restart_schedule && (!is_resume || evaluate_only))
            throw std::invalid_argument("--restart-lr-schedule requires a training resume");
        std::optional<TrainingState> previous;
        const auto input_state = mini_gpt::cli::value(args, "--state", resume + ".data");
        if (is_resume && std::filesystem::exists(input_state)) {
            previous = mini_gpt::load_training_state(input_state);
            mini_gpt::restore_configuration_arguments(args, previous->configuration);
        }
        std::size_t previous_context = 0;
        if (change_context) {
            if (!previous || !previous->configuration.contains("--context-length"))
                throw std::invalid_argument("Context transition requires checkpoint data metadata with --context-length");
            previous_context = mini_gpt::cli::size_value(args, "--context-length", 128);
        }
        if ((explicit_selection || change_context || reset_sampler) && !explicit_manifest) {
            const auto found = std::find(args.begin(), args.end(), "--validation-manifest");
            if (found != args.end()) args.erase(found, found + 2);
        }
        const bool overwrite = mini_gpt::cli::has(args, "--overwrite");
        if(initialize_pretrained && overwrite)throw std::invalid_argument("--init-from requires new outputs; --overwrite is not allowed");
        if ((change_context || reset_sampler) && overwrite)
            throw std::invalid_argument("Context transition requires new output files; --overwrite is not allowed");
        const std::size_t additional_steps = mini_gpt::cli::size_value(args, "--steps", 20, change_context || initialize_pretrained ? 0 : 1);
        const std::size_t data_examples=mini_gpt::cli::size_value(args,"--show-data-examples",0,0);
        if(data_examples>10)throw std::invalid_argument("--show-data-examples must not exceed 10");
        const std::size_t batch_size = mini_gpt::cli::size_value(args, "--batch-size", 2);
        const std::size_t context_length = change_context
            ? mini_gpt::cli::size_value(args, "--change-context-length", 128)
            : mini_gpt::cli::size_value(args, "--context-length", 128);
        if (change_context && previous_context == context_length)
            throw std::invalid_argument("Context transition must request a different context length");
        const auto accumulation = mini_gpt::cli::size_value(args, "--gradient-accumulation-steps", 1);
        if (accumulation > 256) throw std::invalid_argument("Maximum gradient accumulation is 256 microbatches");
        const auto layout_name = mini_gpt::cli::value(args, "--batch-layout", "padded");
        mini_gpt::BatchLayout layout;
        if (layout_name == "padded") layout = mini_gpt::BatchLayout::padded;
        else if (layout_name == "trimmed") layout = mini_gpt::BatchLayout::trimmed;
        else if (layout_name == "packed") layout = mini_gpt::BatchLayout::packed;
        else throw std::invalid_argument("--batch-layout must be padded, trimmed or packed");
        const auto overlap = mini_gpt::cli::size_value(args, "--window-overlap", context_length / 2, 0);
        const auto length_bucket = mini_gpt::cli::size_value(args, "--length-bucket", 0, 0);
        if (overlap >= context_length || (length_bucket && length_bucket % batch_size))
            throw std::invalid_argument("Invalid overlap or length bucket (must be a multiple of microbatch size)");
        const auto engine_name = mini_gpt::cli::value(args, "--cuda-engine", "reference");
        double loss_scale = engine_name == "fp16" || explicit_loss_scale
            ? mini_gpt::cli::float_value(args, "--loss-scale", engine_name == "fp16" ? 128.0F : 1.0F) : 1;
#ifdef MINI_GPT_ENABLE_CUDA
        const std::map<std::string, mini_gpt::cuda::Engine> engines{
            {"reference", mini_gpt::cuda::Engine::reference}, {"fp32", mini_gpt::cuda::Engine::fp32},
            {"tf32", mini_gpt::cuda::Engine::tf32}, {"fp16", mini_gpt::cuda::Engine::fp16}};
        if (!engines.contains(engine_name)) throw std::invalid_argument("Invalid --cuda-engine");
        mini_gpt::cuda::set_engine(engines.at(engine_name));
#else
        if (engine_name != "reference") throw std::invalid_argument("--cuda-engine requires a CUDA build");
#endif
        if (!std::isfinite(loss_scale) || loss_scale < 1 || loss_scale > 65536 ||
            (engine_name != "fp16" && loss_scale != 1))
            throw std::invalid_argument("--loss-scale requires FP16 and must be in [1, 65536]");
        const std::size_t save_every = mini_gpt::cli::size_value(args, "--save-every", 50, 0);
        const std::size_t eval_every = mini_gpt::cli::size_value(args, "--eval-every", 10, 0);
        const std::size_t validation_samples = mini_gpt::cli::size_value(args, "--validation-samples", 16);
        mini_gpt::ValidationOptions validation_options;
        validation_options.samples = validation_samples;
        validation_options.mode = mini_gpt::cli::value(args, "--validation-mode", "distributed");
        validation_options.seed = mini_gpt::cli::size_value(args, "--validation-seed", 42, 0);
        if (validation_options.mode != "distributed" && validation_options.mode != "sequential")
            throw std::invalid_argument("--validation-mode must be distributed or sequential");
        const auto validation_repeats = mini_gpt::cli::size_value(args, "--validation-repeats", 1);
        if (!evaluate_only && validation_repeats != 1) throw std::invalid_argument("--validation-repeats requires --eval-only");
        const std::size_t log_every = mini_gpt::cli::size_value(args, "--log-every", 1);
        const auto seed_value = mini_gpt::cli::size_value(args, "--seed", 42, 0);
        if (seed_value > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("seed exceeds uint32");
        const std::uint32_t seed = static_cast<std::uint32_t>(seed_value);
        const double clipping = mini_gpt::cli::float_value(args, "--clip", 1.0F);
        if (!std::isfinite(clipping) || clipping <= 0.0) {
            throw std::invalid_argument("--clip debe ser positivo");
        }

        CheckpointPaths output = is_resume
            ? next_paths(resume)
            : initialize_pretrained ? derived_paths(std::filesystem::path(init_from).parent_path()/(std::filesystem::path(init_from).stem().string()+"_finetune.bin"))
                                    : derived_paths("gpt_checkpoint.bin");
        output = derived_paths(mini_gpt::cli::value(args, "--output-model", output.model.string()));
        output.optimizer = mini_gpt::cli::value(args, "--output-optimizer", output.optimizer.string());
        output.state = mini_gpt::cli::value(args, "--output-state", output.state.string());
        if (normalized_path(output.model) == normalized_path(output.optimizer) ||
            normalized_path(output.model) == normalized_path(output.state) ||
            normalized_path(output.optimizer) == normalized_path(output.state))
            throw std::invalid_argument("Checkpoint output files must be distinct");
        if (!evaluate_only) {
            mini_gpt::cli::require_output_file(output.model, overwrite);
            mini_gpt::cli::require_output_file(output.optimizer, overwrite);
            mini_gpt::cli::require_output_file(output.state, overwrite);
        }

        const std::string corpus_arg = mini_gpt::cli::value(args, "--corpus", "");
        const std::string tokenizer_arg = mini_gpt::cli::value(args, "--tokenizer", "");
        const std::string corpus_path = !corpus_arg.empty() ? corpus_arg
            : previous ? previous->corpus_path
                       : "";
        const std::string tokenizer_path = !tokenizer_arg.empty() ? tokenizer_arg
            : previous ? previous->tokenizer_path
                       : initialization_state ? initialization_state->tokenizer_path
                       : "";
        if (corpus_path.empty() || tokenizer_path.empty()) {
            throw std::invalid_argument("Debes indicar --corpus y --tokenizer, o usar un checkpoint con metadatos");
        }
        const auto input = mini_gpt::dataset_input(args, corpus_path);
        if (!input.parquet && !input.conversational && !input.tsv &&
            (layout == mini_gpt::BatchLayout::packed || overlap != context_length / 2 || length_bucket))
            throw std::invalid_argument("Packing, overlap and length buckets require structured documents");
        if (reset_sampler && (!previous || previous->configuration.empty()))
            throw std::invalid_argument("Sampler transition requires full saved data state");
        if (previous && previous->configuration.contains("--context-length")) {
            const auto& old = previous->configuration;
            const auto old_context = std::stoull(old.at("--context-length"));
            if (!change_context && old_context != context_length)
                throw std::invalid_argument("Resume configuration/data mismatch: --context-length");
            const auto old_overlap = old.contains("--window-overlap") ? std::stoull(old.at("--window-overlap")) :
                old_context / 2;
            const auto old_bucket = old.contains("--length-bucket") ? std::stoull(old.at("--length-bucket")) : 0;
            if (((!change_context && overlap != old_overlap) || length_bucket != old_bucket) && !reset_sampler)
                throw std::invalid_argument("Changing window overlap or buckets requires --reset-window-sampler");
        }
        mini_gpt::cli::require_input_file(tokenizer_path);
        if(initialization_state && mini_gpt::file_fingerprint(tokenizer_path)!=initialization_state->configuration.at("tokenizer_fingerprint"))
            throw std::invalid_argument("Tokenizer does not match pretrained checkpoint");
        if ((input.conversational || input.parquet || input.tsv) && is_resume && (!previous || previous->configuration.empty()))
            throw std::invalid_argument("Conversational resume requires compatible version-2 data metadata");
        if (previous && !previous->configuration.empty()) {
            for (const auto& [key, path] : std::map<std::string, std::string>{
                {"model_fingerprint", resume},
                {"optimizer_fingerprint", mini_gpt::cli::value(args, "--optimizer", derived_paths(resume).optimizer.string())}}) {
                const auto found = previous->configuration.find(key);
                if (found == previous->configuration.end() || found->second != mini_gpt::file_fingerprint(path))
                    throw std::invalid_argument("Checkpoint files do not match saved metadata: " + key);
            }
        }

        AdamWConfig optimizer_config;
        optimizer_config.learning_rate = mini_gpt::cli::float_value(args, "--lr", 0.0003F);
        optimizer_config.beta1 = mini_gpt::cli::float_value(args, "--beta1", 0.9F);
        optimizer_config.beta2 = mini_gpt::cli::float_value(args, "--beta2", 0.999F);
        optimizer_config.epsilon = mini_gpt::cli::float_value(args, "--epsilon", 1.0e-8F);
        optimizer_config.weight_decay = mini_gpt::cli::float_value(args, "--weight-decay", 0.01F);

        const BPETokenizer tokenizer = BPETokenizer::load(tokenizer_path);
        GPT model = is_resume || initialize_pretrained
            ? GPT::load(is_resume?resume:init_from)
            : GPT(
                tokenizer.vocab_size(),
                mini_gpt::cli::size_value(args, "--embedding-dim", 256),
                mini_gpt::cli::size_value(args, "--num-heads", 4),
                mini_gpt::cli::size_value(args, "--num-layers", 4),
                mini_gpt::cli::size_value(args, "--mlp-hidden-dim", 1024),
                mini_gpt::cli::size_value(args, "--max-seq-len", 128),
                seed);
        if (tokenizer.vocab_size() != model.vocab_size()) {
            throw std::invalid_argument("El vocabulario no es compatible con el modelo");
        }
        if (context_length > model.max_seq_len() || model.max_seq_len() > 256) {
            throw std::invalid_argument("El contexto excede max_seq_len del modelo o el máximo 256");
        }

        AdamW optimizer = is_resume
            ? AdamW::load(
                mini_gpt::cli::value(
                    args, "--optimizer", derived_paths(resume).optimizer.string()),
                model)
            : AdamW(model, optimizer_config);
        if (is_resume) {
            mini_gpt::cli::require_input_file(
                mini_gpt::cli::value(args, "--optimizer", derived_paths(resume).optimizer.string()));
            if (explicit_learning_rate) optimizer.set_learning_rate(optimizer_config.learning_rate);
        }

        const auto schedule_name = mini_gpt::cli::value(args, "--lr-schedule", "constant");
        const auto warmup = mini_gpt::cli::size_value(args, "--warmup-steps", 0, 0);
        const auto decay = mini_gpt::cli::size_value(args, "--decay-steps", 0, 0);
        const auto min_lr = mini_gpt::cli::float_value(args, "--min-lr", 0);
        if ((schedule_name != "constant" && schedule_name != "cosine") ||
            ((schedule_name == "cosine") != (decay > 0)))
            throw std::invalid_argument("Cosine requires --decay-steps > 0; constant requires zero decay");
        const bool prior_schedule = previous && previous->configuration.contains("scheduler.anchor");
        if (prior_schedule && (explicit_schedule || explicit_learning_rate) && !restart_schedule)
            throw std::invalid_argument("Changing a saved learning rate schedule requires --restart-lr-schedule");
        if (is_resume && !prior_schedule && (warmup || decay) && !restart_schedule)
            throw std::invalid_argument("Starting a learning rate schedule on resume requires --restart-lr-schedule");
        const auto anchor = prior_schedule && !restart_schedule
            ? std::stoull(previous->configuration.at("scheduler.anchor")) : optimizer.step_count();
        if (anchor > optimizer.step_count()) throw std::invalid_argument("Invalid scheduler anchor");
        const double base_lr = prior_schedule && !explicit_learning_rate
            ? std::stod(previous->configuration.at("scheduler.base"))
            : optimizer.config().learning_rate;
        const mini_gpt::LearningRateSchedule schedule{base_lr, min_lr, warmup, decay};
        static_cast<void>(schedule.rate(optimizer.step_count() - anchor));

        auto configuration = mini_gpt::dataset_configuration(input);
        configuration["--tokenizer"] = normalized_path(tokenizer_path);
        configuration["--batch-size"] = std::to_string(batch_size);
        configuration["--context-length"] = std::to_string(context_length);
        configuration["--seed"] = std::to_string(seed);
        configuration["--clip"] = precise(clipping);
        configuration["tokenizer_fingerprint"] = mini_gpt::file_fingerprint(tokenizer_path);
        if(initialization_state) {
            configuration["initialization.model_fingerprint"]=initialization_state->configuration.at("model_fingerprint");
            configuration["initialization.source_step"]=initialization_state->configuration.contains("optimizer_step")?initialization_state->configuration.at("optimizer_step"):"unknown";
            configuration["initialization.optimizer"]="fresh-adamw-v1";
        }
        std::optional<TextDataLoader> prepared_loader;
        mini_gpt::ValidationDocuments validation_documents;
        if (input.parquet || input.tsv) {
            mini_gpt::ArticleDataset dataset;
            if(input.tsv) {
                auto tsv=mini_gpt::load_tsv_dataset(input.options,input.comments);
                mini_gpt::print_tsv_stats(std::cout,tsv);dataset=std::move(tsv.documents);
            } else {dataset=mini_gpt::load_parquet_dataset(input.options,input.articles);mini_gpt::print_article_stats(std::cout,dataset);}
            configuration["dataset_fingerprint"] = dataset.fingerprint;
            validation_documents = mini_gpt::validation_documents(dataset);
            auto training=mini_gpt::encode_articles(tokenizer,dataset.training,4);
            auto validation=mini_gpt::encode_articles(tokenizer,dataset.validation,4);
            if(input.tsv) {
                for(const auto& [name,records]:std::initializer_list<std::pair<const char*,const std::vector<mini_gpt::Article>*>>{
                    {"train",&dataset.training},{"validation",&dataset.validation},{"test",&dataset.test}}) {
                    std::size_t tokens=0,targets=0;
                    for(const auto& r:mini_gpt::encode_articles(tokenizer,*records)){tokens+=r.ids.size();targets+=r.ids.size()-1;}
                    std::cout<<"TSV tokens split="<<name<<" documents="<<records->size()<<" tokens="<<tokens<<" supervised_targets="<<targets<<" template=mini-gpt-article-v1\n";
                }
            }
            prepared_loader.emplace(std::move(training),std::move(validation), context_length, batch_size, seed, true, overlap, length_bucket);
        } else if (input.conversational) {
            const auto dataset = mini_gpt::load_conversation_dataset(input.options);
            mini_gpt::print_dataset_stats(std::cout, dataset);
            configuration["dataset_fingerprint"] = dataset.fingerprint;
            validation_documents = mini_gpt::validation_documents(dataset);
            auto training=mini_gpt::encode_conversations(tokenizer,dataset.training,input.assistant_only);
            auto validation=mini_gpt::encode_conversations(tokenizer,dataset.validation,input.assistant_only);
            report_conversation_tokens("train",training,input.assistant_only,context_length);
            report_conversation_tokens("validation",validation,input.assistant_only,context_length);
            show_conversation_examples(tokenizer,dataset.training,training,data_examples);
            prepared_loader.emplace(std::move(training),std::move(validation),context_length,batch_size,seed,true,overlap,length_bucket);
        } else {
            const std::string corpus = mini_gpt::read_utf8_file(corpus_path);
            const auto split = input.options.validation_ratio == 0 ? mini_gpt::CorpusSplit{corpus, ""} :
                mini_gpt::split_corpus_utf8(corpus, input.options.validation_ratio);
            prepared_loader.emplace(tokenizer, split.training, split.validation, context_length, batch_size, seed);
            validation_documents = mini_gpt::validation_documents(split);
            configuration["dataset_fingerprint"] = mini_gpt::file_fingerprint(corpus_path);
        }
        TextDataLoader& loader = *prepared_loader;
        if(initialize_pretrained || input.tsv || input.options.reader.dataset_schema=="oasst2")
            std::cout<<"DataLoader training_windows="<<loader.training_sample_count()<<" validation_windows="<<loader.validation_sample_count()
                <<" context="<<context_length<<" batch="<<batch_size<<'\n'<<std::flush;
        if (previous && !previous->configuration.empty()) {
            for (const auto& [key, value] : configuration) {
                // Only this explicit transition may change window length. All identities,
                // partitions, masks, batch size and seeds remain strictly checked.
                if (change_context && key == "--context-length") continue;
                const auto found = previous->configuration.find(key);
                if (found == previous->configuration.end() || found->second != value)
                    throw std::invalid_argument("Resume configuration/data mismatch: " + key);
            }
            const auto found = previous->configuration.find("optimizer_step");
            if (found == previous->configuration.end() || found->second != std::to_string(optimizer.step_count()))
                throw std::invalid_argument("Optimizer step does not match data state");
        }
        if (previous) {
            for (const auto& [key, value] : previous->configuration)
                if (key.starts_with("context_change.") || key.starts_with("initialization.") || key.starts_with("sampler_reset.")) configuration[key] = value;
        }
        if (change_context) {
            configuration["context_change.from"] = std::to_string(previous_context);
            configuration["context_change.to"] = std::to_string(context_length);
            configuration["context_change.optimizer_step"] = std::to_string(optimizer.step_count());
            configuration["context_change.previous_epoch"] = std::to_string(previous->epoch);
            configuration["context_change.previous_cursor"] = std::to_string(previous->data.training_cursor);
            configuration["context_change.previous_processed_tokens"] = std::to_string(previous->processed_tokens);
            configuration["context_change.source_model"] = previous->configuration.at("model_fingerprint");
            configuration["context_change.source_optimizer"] = previous->configuration.at("optimizer_fingerprint");
            configuration["context_change.sampler"] = "restart-seed-v1";
        }
        if (loader.training_sample_count() == 0) {
            throw std::runtime_error("El corpus no contiene suficientes tokens para entrenar");
        }

        const bool same_dataset = previous &&
            normalized_path(previous->corpus_path) == normalized_path(corpus_path) &&
            normalized_path(previous->tokenizer_path) == normalized_path(tokenizer_path);
        if (change_context) {
            // The constructor has built and shuffled the NEW windows from the saved seed.
            // Never restore old indices/cursors/RNG, even when their sizes happen to match.
            std::cout << "Context transition: " << previous_context << " -> " << context_length
                      << " optimizer_step=" << optimizer.step_count()
                      << " sampler=restart-seed-v1 seed=" << seed
                      << " epoch=1 training_cursor=0 validation_cursor=0"
                      << " training_windows=" << loader.training_sample_count()
                      << " validation_windows=" << loader.validation_sample_count() << '\n' << std::flush;
        } else if (reset_sampler) {
            std::cout << "Sampler transition: overlap=" << overlap << " length_bucket=" << length_bucket
                      << " preserved_optimizer_step=" << optimizer.step_count() << " epoch=1 training_cursor=0\n";
        } else if (same_dataset) {
            try {
                loader.restore_state(previous->data);
            } catch (const std::invalid_argument&) {
                if (!previous->configuration.empty()) throw;
                std::cout << "El estado de datos no es compatible; se inicia un nuevo muestreo.\n";
            }
        } else if (previous) {
            std::cout << "Corpus o vocabulario cambiado: se conservan pesos y AdamW, pero se reinicia el muestreo.\n";
        }

        std::optional<mini_gpt::ValidationCatalog> validation_catalog;
        std::optional<mini_gpt::ValidationManifest> validation_manifest;
        std::filesystem::path validation_manifest_path;
        if (loader.validation_sample_count() != 0) {
            validation_catalog = mini_gpt::make_validation_catalog(loader, std::move(validation_documents),
                configuration.at("dataset_fingerprint"), configuration.at("tokenizer_fingerprint"),
                configuration.at("template") + ":assistant-only=" + configuration.at("--assistant-only") +
                    (overlap == context_length / 2 ? "" : ":overlap=" + std::to_string(overlap)));
            validation_manifest_path = mini_gpt::cli::value(args, "--validation-manifest", "");
            if (change_context && previous->configuration.contains("--validation-manifest") &&
                !validation_manifest_path.empty() && normalized_path(validation_manifest_path) ==
                    normalized_path(previous->configuration.at("--validation-manifest")))
                throw std::invalid_argument("Context transition requires a different validation manifest");
            if (validation_manifest_path.empty()) {
                const auto parent = evaluate_only ? std::filesystem::path(resume).parent_path() : output.state.parent_path();
                validation_manifest_path = parent / ("validation-" + validation_catalog->identity + "-" + validation_options.mode + "-" +
                    std::to_string(validation_options.samples) + "-" + std::to_string(validation_options.seed) + ".manifest");
            }
            if ((change_context || initialize_pretrained) && !evaluate_only &&
                (normalized_path(validation_manifest_path) == normalized_path(output.model) ||
                 normalized_path(validation_manifest_path) == normalized_path(output.optimizer) ||
                 normalized_path(validation_manifest_path) == normalized_path(output.state)))
                throw std::invalid_argument("Validation manifest and checkpoint output paths must be distinct");
            if (previous && previous->configuration.contains("--validation-manifest") &&
                normalized_path(validation_manifest_path) == normalized_path(previous->configuration.at("--validation-manifest"))) {
                const auto found = previous->configuration.find("validation_manifest_fingerprint");
                if (found == previous->configuration.end() || !std::filesystem::exists(validation_manifest_path) ||
                    mini_gpt::file_fingerprint(validation_manifest_path) != found->second)
                    throw std::invalid_argument("Saved validation manifest missing or modified");
            }
            validation_manifest = mini_gpt::prepare_validation(loader, *validation_catalog, validation_options, validation_manifest_path);
            std::cout << "Validation selection policy=" << validation_options.mode << " seed=" << validation_options.seed
                << " requested=" << validation_options.samples << " windows=" << validation_manifest->windows.size()
                << " articles=" << validation_manifest->articles << " regions=" << validation_manifest->represented_regions << '/' << validation_catalog->regions
                << " available_regions=" << validation_catalog->available_regions << " region_space=" << validation_catalog->region_space
                << " manifest=" << normalized_path(validation_manifest_path) << " fingerprint=" << validation_manifest->fingerprint
                << " loaded=" << validation_manifest->loaded << '\n' << std::flush;
        } else if (evaluate_only || eval_every != 0) throw std::invalid_argument("No validation split; supply validation data or use --eval-every 0");

        std::size_t epoch = same_dataset && !change_context && !reset_sampler ? previous->epoch : 1;
        std::size_t processed_tokens = same_dataset ? previous->processed_tokens : 0;
        std::size_t session_tokens = 0, session_supervised = 0, session_microsteps = 0, clipped_steps = 0;
        std::size_t completed = 0;
        double training_seconds = 0, validation_seconds = 0, checkpoint_seconds = 0;
        float last_loss = 0.0F;
        const auto saved_counter = [&](const char* key) -> std::size_t {
            return previous && previous->configuration.contains(key)
                ? std::stoull(previous->configuration.at(key)) : 0;
        };
        const auto previous_microsteps = saved_counter("engine.microsteps_since_tracking");
        const auto previous_supervised = saved_counter("engine.supervised_since_tracking");
        const auto start_time = std::chrono::steady_clock::now();
        std::signal(SIGINT, handle_interrupt);
        stop_requested = 0;

        const auto evaluate = [&](EvaluationCounts& counts) {
            const auto start = std::chrono::steady_clock::now();
#ifdef MINI_GPT_ENABLE_CUDA
            struct RestorePrecision {
                mini_gpt::cuda::Engine engine = mini_gpt::cuda::engine();
                ~RestorePrecision() { mini_gpt::cuda::set_engine(engine); }
            } restore;
            if (restore.engine != mini_gpt::cuda::Engine::reference)
                mini_gpt::cuda::set_engine(mini_gpt::cuda::Engine::fp32);
#endif
            const auto loss = evaluate_subset(loader, model, *validation_manifest, *validation_catalog, counts);
            validation_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return loss;
        };
        const auto save_checkpoint = [&]() {
            const auto start = std::chrono::steady_clock::now();
            model.save(output.model);
            optimizer.save(output.optimizer);
            auto saved_configuration = configuration;
            saved_configuration["model_fingerprint"] = mini_gpt::file_fingerprint(output.model);
            saved_configuration["optimizer_fingerprint"] = mini_gpt::file_fingerprint(output.optimizer);
            saved_configuration["optimizer_step"] = std::to_string(optimizer.step_count());
            saved_configuration["--gradient-accumulation-steps"] = std::to_string(accumulation);
            saved_configuration["--batch-layout"] = layout_name;
            if (overlap != context_length / 2) saved_configuration["--window-overlap"] = std::to_string(overlap);
            saved_configuration["--length-bucket"] = std::to_string(length_bucket);
            saved_configuration["--cuda-engine"] = engine_name;
            if (engine_name == "fp16") saved_configuration["--loss-scale"] = precise(loss_scale);
            saved_configuration["engine.microsteps_since_tracking"] = std::to_string(previous_microsteps + session_microsteps);
            saved_configuration["engine.supervised_since_tracking"] = std::to_string(previous_supervised + session_supervised);
            if (reset_sampler) saved_configuration["sampler_reset.from_step"] = std::to_string(optimizer.step_count() - completed);
            if (warmup || decay) {
                saved_configuration["scheduler.anchor"] = std::to_string(anchor);
                saved_configuration["scheduler.base"] = precise(base_lr);
                saved_configuration["--lr-schedule"] = schedule_name;
                saved_configuration["--warmup-steps"] = std::to_string(warmup);
                saved_configuration["--decay-steps"] = std::to_string(decay);
                saved_configuration["--min-lr"] = precise(min_lr);
            }
            if (validation_manifest) {
                saved_configuration["--validation-mode"] = validation_options.mode;
                saved_configuration["--validation-seed"] = std::to_string(validation_options.seed);
                saved_configuration["--validation-samples"] = std::to_string(validation_options.samples);
                saved_configuration["--validation-manifest"] = normalized_path(validation_manifest_path);
                saved_configuration["validation_manifest_fingerprint"] = validation_manifest->fingerprint;
            }
            mini_gpt::save_training_state(output.state, TrainingState{
                normalized_path(corpus_path), normalized_path(tokenizer_path),
                epoch, processed_tokens, loader.state(), std::move(saved_configuration)});
            checkpoint_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };

        std::cout << std::fixed << std::setprecision(6)
                  << "Modo: " << (evaluate_only ? "evaluación" : is_resume ? "reanudación" : initialize_pretrained ? "fine-tuning desde pesos" : "desde cero")
                  << "\nVocabulario: " << tokenizer.vocab_size()
                  << "\nParámetros: " << model.parameter_count().total()
                  << "\nPasos adicionales: " << (evaluate_only ? 0 : additional_steps)
                  << "\nBatch: " << batch_size << "; contexto: " << context_length
                  << "\nLearning rate: " << optimizer.config().learning_rate
                  << "\nPaso inicial de AdamW: " << optimizer.step_count() << '\n' << std::flush;
        if(initialization_state)std::cout<<"Pretrained initialization: source_step="<<configuration.at("initialization.source_step")
            <<" optimizer=fresh-adamw-v1 step="<<optimizer.step_count()<<" sampler_cursor=0\n"<<std::flush;
        std::cout << "Engine=" << engine_name << " microbatch_windows=" << batch_size << " accumulation=" << accumulation
                  << " layout=" << layout_name << " overlap=" << overlap << " length_bucket=" << length_bucket
                  << " LR_next=" << std::setprecision(10) << schedule.rate(optimizer.step_count() - anchor)
                  << " setup_seconds=" << std::chrono::duration<double>(start_time - setup_start).count()
                  << '\n' << std::setprecision(6) << std::flush;
        if (evaluate_only) {
            const auto sampler = loader.state();
            double first = 0;
            for (std::size_t repeat = 0; repeat < validation_repeats; ++repeat) {
                EvaluationCounts counts;
                const double loss = evaluate(counts);
                if (repeat == 0) first = loss;
                std::cout << std::setprecision(9) << "Validation Loss evaluation " << repeat+1 << ": " << loss
                    << " perplexity=" << mini_gpt::perplexity(loss) << " difference_from_first=" << std::abs(loss-first) << '\n';
                print_evaluation_counts(counts);
            }
            if (!(loader.state() == sampler)) throw std::logic_error("Evaluation changed sampler state");
            std::cout << "Evaluation only: optimizer_step=" << optimizer.step_count() << " sampler_unchanged=1 checkpoint_saved=0\n" << std::flush;
            return 0;
        }
        if (eval_every != 0) {
            if (loader.validation_sample_count() == 0)
                throw std::invalid_argument("No validation split; supply official validation data or use --eval-every 0");
            EvaluationCounts counts;
            const double initial_validation = evaluate(counts);
            std::cout << "Validation Loss inicial: " << initial_validation
                      << "\nPerplexity inicial: " << mini_gpt::perplexity(initial_validation) << '\n';
            print_evaluation_counts(counts);
        }

        while (completed < additional_steps && stop_requested == 0) {
            // Finish the current effective update on SIGINT. A checkpoint always
            // pairs a committed optimizer update with the cursor that produced it.
            std::vector<mini_gpt::SequenceBatch> batches;
            batches.reserve(accumulation);
            for (std::size_t micro = 0; micro < accumulation; ++micro) {
                auto batch = loader.next_batch();
                if (!batch) {
                    if (!batches.empty()) break; // Commit the short update at epoch end.
                    ++epoch;
                    loader.reset_epoch();
                    batch = loader.next_batch();
                    if (!batch) throw std::logic_error("Empty training epoch");
                }
                batches.push_back(mini_gpt::arrange_batch(std::move(*batch), layout));
            }
            const double effective_rate = schedule.rate(optimizer.step_count() - anchor);
            const auto stats = mini_gpt::train_update(model, optimizer, batches, clipping, loss_scale, effective_rate);
            ++completed;
            processed_tokens += stats.real;
            session_tokens += stats.real;
            session_supervised += stats.supervised;
            session_microsteps += stats.microsteps;
            clipped_steps += stats.clipping_factor < 1;
            training_seconds += stats.seconds;
            const float loss = static_cast<float>(stats.loss);
            last_loss = loss;
            const double step_seconds = stats.seconds;
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time).count();

            const bool should_log = completed % log_every == 0 || completed == additional_steps;
            if (should_log) {
                std::cout << "Paso " << optimizer.step_count()
                          << " (+" << completed << "): loss=" << loss
                          << " perplexity=" << mini_gpt::perplexity(loss)
                          << " tokens/s=" << stats.real / step_seconds
                          << " loss_tokens=" << stats.supervised
                          << " excluded_tokens=" << stats.positions - stats.supervised
                          << " padding_tokens=" << stats.positions - stats.real
                          << " gradient_norm_before_clip=" << stats.norm_before
                          << " gradient_norm_after_clip=" << stats.norm_after
                          << " clip_factor=" << stats.clipping_factor
                          << " microsteps=" << stats.microsteps << " microsteps_session=" << session_microsteps
                          << " optimizer_seconds=" << stats.optimizer_seconds
                          << " microbatch_seconds=" << stats.microbatch_seconds / stats.microsteps
                          << " positions/s=" << stats.positions / step_seconds
                          << " supervised/s=" << stats.supervised / step_seconds
                          << " lr=" << std::setprecision(10) << effective_rate << std::setprecision(6)
                          << " loss_scale=" << loss_scale << " overflow_retries=" << stats.overflow_retries
                          << " tiempo_paso=" << step_seconds << "s"
                          << " total=" << elapsed << "s\n" << std::flush;
            }
            if (eval_every != 0 && completed % eval_every == 0) {
                EvaluationCounts counts;
                const double validation = evaluate(counts);
                std::cout << "  Validation Loss: " << validation
                          << " perplexity=" << mini_gpt::perplexity(validation) << '\n';
                print_evaluation_counts(counts);
            }
            if (save_every != 0 && completed % save_every == 0) {
                save_checkpoint();
                std::cout << "  Checkpoint guardado en " << output.model.string() << '\n';
            }
        }

        save_checkpoint();
        if (stop_requested != 0) {
            std::cout << "Interrupción recibida: checkpoint guardado.\n";
        }
        if (eval_every != 0) {
            EvaluationCounts counts;
            const double validation = evaluate(counts);
            std::cout << "Validation Loss final: " << validation
                      << "\nPerplexity final: " << mini_gpt::perplexity(validation) << '\n';
            print_evaluation_counts(counts);
        }
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time).count();
        std::cout << "Última training loss: " << last_loss
                  << "\nPasos adicionales completados: " << completed
                  << "\nPaso total de AdamW: " << optimizer.step_count()
                  << "\nTiempo total: " << elapsed << "s"
                  << "\nTraining seconds: " << training_seconds << " validation_seconds=" << validation_seconds
                  << " checkpoint_seconds=" << checkpoint_seconds << " clipped_updates=" << clipped_steps
                  << " supervised_session=" << session_supervised << " microsteps_session=" << session_microsteps
                  << "\nTokens/s medio: " << (training_seconds > 0 ? session_tokens / training_seconds : 0)
                  << "\nCheckpoint final: " << output.model.string()
                  << "\nAdamW: " << output.optimizer.string()
                  << "\nDatos: " << output.state.string() << '\n' << std::flush;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
