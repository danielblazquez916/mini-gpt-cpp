#include "audit_reference.hpp"
#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#endif
#include "mini_gpt/adamw.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/inference.hpp"
#include "mini_gpt/cli.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <sstream>
#include <utility>

namespace {
using namespace mini_gpt;
void check(bool condition, const std::string& text) { if (!condition) throw std::runtime_error(text); }
void near(double actual, double expected, double absolute, double relative, const std::string& text) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > absolute + relative * std::abs(expected)) {
        std::ostringstream out; out << std::setprecision(12) << text << ": actual=" << actual << " expected=" << expected;
        throw std::runtime_error(out.str());
    }
}
template<class F> void invalid(F action) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}
void loss_oracle() {
    double worst_loss = 0, worst_gradient = 0;
    for (std::size_t vocab : {3U, 17U, 2048U}) {
        Tensor logits = Tensor::random({2, 7, vocab}, 923, -30, 30);
        std::vector<std::uint32_t> targets(14);
        for (std::size_t i = 0; i < targets.size(); ++i) targets[i] = static_cast<std::uint32_t>((i * 13) % vocab);
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<std::uint8_t> mask(kind == 0 ? 0 : 14, 1);
            if (kind == 2) for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = i % 3 == 0 ? 1 : 0;
            auto reference = audit_reference::cross_entropy(logits, targets, mask, true);
            const double loss = cross_entropy(logits, targets, mask);
            near(loss, reference.mean, 5e-6, 1e-6, "CE reference");
            worst_loss = std::max(worst_loss, std::abs(loss - reference.mean));
            const Tensor gradient = cross_entropy_backward(logits, targets, mask);
            for (std::size_t i = 0; i < gradient.size(); ++i) {
                near(gradient.data()[i], reference.gradient[i], 3e-8, 2e-6, "CE derivative reference");
                worst_gradient = std::max(worst_gradient, std::abs(gradient.data()[i] - reference.gradient[i]));
            }
        }
        invalid([&] { static_cast<void>(cross_entropy(logits, targets, std::vector<std::uint8_t>(14, 0))); });
        invalid([&] { static_cast<void>(cross_entropy_backward(logits, targets, std::vector<std::uint8_t>(14, 0))); });
    }
    const Tensor masked({1, 2, 3}, {0, 0, 0, NAN, INFINITY, -INFINITY});
    near(cross_entropy(masked, std::vector<std::uint32_t>{1, 99999}, std::vector<std::uint8_t>{1, 0}),
        std::log(3.0), 1e-6, 0, "Inactive positions excluded");
    // Identical allocation sizes with changing contents and masks exercise pooled device buffers.
    for (std::size_t iteration = 0; iteration < 24; ++iteration) {
        const Tensor logits = Tensor::random({2, 7, 17}, static_cast<std::uint32_t>(iteration + 400), -10, 10);
        std::vector<std::uint32_t> targets(14);
        std::vector<std::uint8_t> mask(14, 0);
        for (std::size_t i = 0; i < 14; ++i) {
            targets[i] = static_cast<std::uint32_t>((i + iteration) % 17);
            mask[i] = (i + iteration) % (iteration % 4 + 2) == 0 ? 1 : 0;
        }
        const auto reference = audit_reference::cross_entropy(logits, targets, mask, true);
        const Tensor gradient = cross_entropy_backward(logits, targets, mask);
        near(cross_entropy(logits, targets, mask), reference.mean, 3e-6, 1e-6, "Buffer reuse loss");
        for (std::size_t i = 0; i < gradient.size(); ++i)
            near(gradient.data()[i], reference.gradient[i], 3e-8, 2e-6, "Buffer reuse gradient/mask");
    }
    std::cout << "oracle_max_loss_error=" << worst_loss << " oracle_max_gradient_error=" << worst_gradient << '\n';
}
void large_offset() {
    for (float shift : {1e20F, -1e20F}) {
        const Tensor logits({1, 1, 3}, {shift, shift, shift});
        near(cross_entropy(logits, std::vector<std::uint32_t>{0}), std::log(3.0), 1e-6, 0,
            "Common logit offset must preserve CE");
    }
}
void continuation_underflow() {
    GPT model(4, 2, 1, 1, 4, 4, 15);
    std::fill(model.final_norm().gamma().data().begin(), model.final_norm().gamma().data().end(), 0.0F);
    std::fill(model.final_norm().beta().data().begin(), model.final_norm().beta().data().end(), 1.0F);
    std::fill(model.output_weights().data().begin(), model.output_weights().data().end(), 0.0F);
    model.output_weights().at({0, 0}) = -1000;
    const std::vector<std::uint32_t> prompt{1}, expected{0};
    const auto result = evaluate_continuation(model, prompt, expected);
    near(result.loss, 1000 + std::log(3.0), 1e-4, 0, "Continuation NLL must not clip at float underflow");
}
void mutable_alias() {
    Tensor parameter = Tensor::ones({2, 3});
    Tensor gradient = Tensor::ones({2, 3});
    auto retained = parameter.data();
    AdamWConfig config; config.learning_rate = 0.1F;
    AdamW optimizer({{&parameter, &gradient, true, "parameter"}}, config);
    optimizer.step();
    retained[0] = 7;
    const Tensor product = parameter.matmul(Tensor::ones({3, 1}));
    near(product.data()[0], 8.8, 2e-6, 0, "Retained span mutation after CUDA AdamW must be visible");
    near(retained[1], 0.9, 2e-6, 0, "Retained span must see CUDA updates");
}
std::map<std::string, std::vector<double>> snapshot;
void record(const std::string& name, const Tensor& tensor) {
    const auto data = tensor.data(); snapshot[name] = std::vector<double>(data.begin(), data.end());
}
void gradient_check_and_updates() {
    GPT model(9, 8, 2, 2, 12, 5, 102);
    auto parameters = gpt_parameters(model);
    std::mt19937 random(319);
    std::uniform_real_distribution<float> weight(-0.3F, 0.3F);
    for (const auto& binding : parameters) {
        if (binding.name.find("gamma") != std::string::npos) continue;
        for (auto& value : binding.parameter->data()) value = weight(random);
    }
    const std::vector<std::uint32_t> inputs{1, 4, 2, 3, 1, 6, 4, 1}, targets{4, 2, 3, 7, 6, 4, 1, 2};
    const std::vector<std::uint8_t> mask{0, 1, 1, 0, 1, 0, 1, 1};
    model.zero_grad();
    const auto loss = model.backward(inputs, 2, 4, targets, mask);
    snapshot["loss"] = {loss};
    record("logits", model.forward(inputs, 2, 4));
    std::map<std::string, std::vector<float>> original, gradients;
    for (const auto& binding : parameters) {
        const auto values = std::as_const(*binding.parameter).data();
        original[binding.name] = {values.begin(), values.end()};
        const auto derivative = std::as_const(*binding.gradient).data();
        gradients[binding.name] = {derivative.begin(), derivative.end()};
        record("gradient." + binding.name, *binding.gradient);
    }
    double maximum_error = 0;
    std::size_t checks = 0;
    for (const auto& binding : parameters) {
        const auto& derivative = gradients.at(binding.name);
        const auto strongest = static_cast<std::size_t>(std::max_element(derivative.begin(), derivative.end(),
            [](float a, float b) { return std::abs(a) < std::abs(b); }) - derivative.begin());
        for (const auto index : {strongest, derivative.size() / 2}) {
            auto values = binding.parameter->data();
            const float saved = values[index], step = 0.002F;
            values[index] = saved + step;
            const auto positive = audit_reference::cross_entropy(model.forward(inputs, 2, 4), targets, mask).mean;
            values[index] = saved - step;
            const auto negative = audit_reference::cross_entropy(model.forward(inputs, 2, 4), targets, mask).mean;
            values[index] = saved;
            const auto numerical = (positive - negative) / (2 * step);
            near(derivative[index], numerical, 2e-4, 0.015, "Gradient " + binding.name);
            maximum_error = std::max(maximum_error, std::abs(derivative[index] - numerical));
            ++checks;
        }
    }
    model.backward(inputs, 2, 4, targets, mask);
    for (const auto& binding : parameters) {
        const auto values = std::as_const(*binding.gradient).data();
        for (std::size_t i = 0; i < values.size(); ++i)
            near(values[i], 2 * gradients.at(binding.name)[i], 2e-6, 1e-5, "Accumulation " + binding.name);
    }
    model.zero_grad();
    for (const auto& binding : parameters)
        for (auto value : std::as_const(*binding.gradient).data()) check(value == 0, "zero_grad " + binding.name);
    model.backward(inputs, 2, 4, targets, mask);
    const auto norm = gradient_global_norm(parameters);
    double independent_norm = 0;
    for (const auto& binding : parameters) for (auto value : std::as_const(*binding.gradient).data())
        independent_norm += static_cast<double>(value) * value;
    independent_norm = std::sqrt(independent_norm);
    near(norm, independent_norm, 1e-7, 1e-6, "Global norm");
    clip_gradients(parameters, norm / 3);
    near(gradient_global_norm(parameters), norm / 3, 1e-7, 1e-6, "Clipping");
    AdamWConfig config; config.learning_rate = 0.005F; config.weight_decay = 0.03F; config.beta2 = 0.99F;
    AdamW optimizer(parameters, config);
    std::map<std::string, std::vector<double>> expected_parameters, first, second;
    for (const auto& binding : parameters) {
        const auto values = std::as_const(*binding.parameter).data();
        expected_parameters[binding.name] = {values.begin(), values.end()};
        first[binding.name].resize(values.size()); second[binding.name].resize(values.size());
    }
    for (int step = 1; step <= 3; ++step) {
        if (step != 1) { model.zero_grad(); model.backward(inputs, 2, 4, targets, mask); clip_gradients(parameters, norm / 3); }
        for (const auto& binding : parameters) {
            const auto derivative = std::as_const(*binding.gradient).data();
            auto& values = expected_parameters[binding.name];
            auto& m = first[binding.name]; auto& v = second[binding.name];
            for (std::size_t i = 0; i < values.size(); ++i) {
                m[i] = static_cast<float>(config.beta1 * m[i] + (1.0 - config.beta1) * derivative[i]);
                v[i] = static_cast<float>(config.beta2 * v[i] + (1.0 - config.beta2) * derivative[i] * derivative[i]);
                const auto corrected_m = m[i] / (1 - std::pow(static_cast<double>(config.beta1), step));
                const auto corrected_v = v[i] / (1 - std::pow(static_cast<double>(config.beta2), step));
                const auto update = config.learning_rate * corrected_m / (std::sqrt(corrected_v) + config.epsilon);
                const auto decay = binding.weight_decay ? config.learning_rate * config.weight_decay * values[i] : 0;
                values[i] = static_cast<float>(values[i] - update - decay);
            }
        }
        optimizer.step();
        for (std::size_t p = 0; p < parameters.size(); ++p) {
            const auto& binding = parameters[p];
            const auto values = std::as_const(*binding.parameter).data();
            for (std::size_t i = 0; i < values.size(); ++i)
                near(values[i], expected_parameters[binding.name][i], 2e-6, 1e-5, "Independent AdamW " + binding.name);
            record("step" + std::to_string(step) + "." + binding.name, *binding.parameter);
            record("moment1." + std::to_string(step) + "." + binding.name, optimizer.state(p).first_moment);
            record("moment2." + std::to_string(step) + "." + binding.name, optimizer.state(p).second_moment);
        }
    }
    std::cout << "gradient_checks=" << checks << " groups=" << parameters.size() << " max_abs_error=" << maximum_error << '\n';
}
void snapshot_io(const std::string& output, const std::string& reference) {
    if (!reference.empty()) {
        std::ifstream file(reference); std::string magic; int version;
        file >> magic >> version; check(magic == "AUDIT_SNAPSHOT" && version == 1, "Snapshot header");
        std::string name; std::size_t size; double worst = 0;
        std::size_t groups = 0;
        while (file >> std::quoted(name) >> size) {
            ++groups;
            check(snapshot.contains(name) && snapshot.at(name).size() == size, "Snapshot group mismatch");
            for (std::size_t i = 0; i < size; ++i) {
                double expected; file >> expected; check(static_cast<bool>(file), "Truncated snapshot");
                const auto actual = snapshot.at(name)[i];
                near(actual, expected, name.starts_with("large_norm.") ? 1e-8 : 3e-5,
                    name.starts_with("large_norm.") ? 1e-4 : 3e-4, "CPU/CUDA " + name);
                worst = std::max(worst, std::abs(actual - expected));
            }
        }
        check(file.eof() && groups == snapshot.size(), "Incomplete CPU/CUDA snapshot comparison");
        std::cout << "cpu_cuda_max_abs_error=" << worst << '\n';
    }
    if (!output.empty()) {
        cli::require_output_file(output, false);
        std::ofstream file(output); file << "AUDIT_SNAPSHOT 1\n" << std::setprecision(17);
        for (const auto& [name, values] : snapshot) {
            file << std::quoted(name) << ' ' << values.size();
            for (auto value : values) file << ' ' << value;
            file << '\n';
        }
        check(static_cast<bool>(file), "Snapshot write");
    }
}
void large_shape_parity() {
    // Actual batch/context/head/MLP/vocabulary dimensions, one block to bound CPU cost.
    GPT model(2048, 256, 4, 1, 1024, 128, 684);
    std::vector<std::uint32_t> inputs(256), targets(256);
    std::vector<std::uint8_t> mask(256);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = static_cast<std::uint32_t>((i * 31 + 7) % 2048);
        targets[i] = static_cast<std::uint32_t>((i * 31 + 38) % 2048);
        mask[i] = i % 128 >= 48 && i % 5 != 0 ? 1 : 0;
    }
    model.zero_grad();
    snapshot["large_loss"] = {model.backward(inputs, 2, 128, targets, mask)};
    record("large_logits", model.forward(inputs, 2, 128));
    for (const auto& binding : gpt_parameters(model)) {
        record("large_gradient." + binding.name, *binding.gradient);
        double norm = 0;
        for (auto value : std::as_const(*binding.gradient).data()) norm += static_cast<double>(value) * value;
        snapshot["large_norm." + binding.name] = {std::sqrt(norm)};
    }
    std::cout << "[PASS] real-shape snapshot: batch=2 context=128 dimension=256 heads=4 hidden=1024 vocabulary=2048\n";
}
void offendes_loss_shape() {
    constexpr std::size_t positions=4*256,vocab=8192;
    const auto logits=Tensor::random({4,256,vocab},8723,-20,20);
    std::vector<std::uint32_t> targets(positions);std::vector<std::uint8_t> mask(positions);
    for(std::size_t i=0;i<positions;++i)targets[i]=static_cast<std::uint32_t>((i*107+19)%vocab);
    double worst_loss=0,worst_gradient=0;
    for(int mode=0;mode<2;++mode) {
        for(std::size_t i=0;i<positions;++i)mask[i]=mode==0||i%256<17;
        const auto oracle=audit_reference::cross_entropy(logits,targets,mask,true);
        const auto loss=cross_entropy(logits,targets,mask);const auto grad=cross_entropy_backward(logits,targets,mask);
        near(loss,oracle.mean,1e-5,1e-6,"OffendES-shape CE");worst_loss=std::max(worst_loss,std::abs(loss-oracle.mean));
        for(std::size_t i=0;i<grad.size();++i) {
            near(grad.data()[i],oracle.gradient[i],1e-8,2e-6,"OffendES-shape CE gradient");
            worst_gradient=std::max(worst_gradient,std::abs(grad.data()[i]-oracle.gradient[i]));
        }
    }
    std::cout<<"[PASS] OffendES CE shape B=4 T=256 V=8192 dense/sparse oracle_max_loss_error="<<worst_loss<<" gradient_error="<<worst_gradient<<'\n';
}
}
int main(int argc, char** argv) {
#ifdef MINI_GPT_ENABLE_CUDA
    if (mini_gpt::cli::has(mini_gpt::cli::collect_arguments(argc, argv), "--fast-fp32"))
        mini_gpt::cuda::set_engine(mini_gpt::cuda::Engine::fp32);
#endif
    int failures = 0;
    const std::pair<const char*, void(*)()> tests[] = {{"independent CE and masks", loss_oracle},
        {"large common logit offset", large_offset}, {"continuation underflow", continuation_underflow},
        {"retained mutable CUDA span", mutable_alias}, {"all-component gradients and AdamW", gradient_check_and_updates}};
    for (const auto& [name, run] : tests) {
        try { run(); std::cout << "[PASS] " << name << '\n'; }
        catch (const std::exception& error) { ++failures; std::cerr << "[FAIL] " << name << ": " << error.what() << '\n'; }
    }
    if (failures) return 1;
    try {
        const auto args = mini_gpt::cli::collect_arguments(argc, argv);
        if (mini_gpt::cli::has(args, "--real-shapes")) large_shape_parity();
        if (mini_gpt::cli::has(args, "--offendes-shapes")) offendes_loss_shape();
        snapshot_io(mini_gpt::cli::value(args, "--snapshot", ""), mini_gpt::cli::value(args, "--compare", ""));
        std::cout << std::flush;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
