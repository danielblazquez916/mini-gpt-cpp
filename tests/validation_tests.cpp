#include "mini_gpt/validation.hpp"
#include "mini_gpt/training_state.hpp"
#include "mini_gpt/gpt.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace mini_gpt;
namespace {
void check(bool good, const char* message) { if (!good) throw std::runtime_error(message); }
template<class F> void rejects(F function) { bool rejected=false;try{function();}catch(const std::exception&){rejected=true;}check(rejected,"Expected rejection"); }
double evaluate(const TextDataLoader& loader, const ValidationManifest& manifest, const GPT& model) {
    double sum=0, reference=0;std::size_t targets=0;
    for(std::size_t offset=0;offset<manifest.windows.size();offset+=loader.batch_size()){
        const auto n=std::min(loader.batch_size(),manifest.windows.size()-offset);
        const auto batch=loader.validation_batch(std::span(manifest.windows).subspan(offset,n));
        const Tensor logits=model.forward(batch.inputs,n,loader.seq_len());
        sum+=double(cross_entropy(logits,batch.targets,batch.mask))*batch.supervised_tokens;targets+=batch.supervised_tokens;
        for(std::size_t p=0;p<batch.mask.size();++p)if(batch.mask[p]){
            auto row=logits.data().subspan(p*model.vocab_size(),model.vocab_size());
            long double maximum=*std::max_element(row.begin(),row.end()),denominator=0;
            for(float x:row)denominator+=std::exp(static_cast<long double>(x)-maximum);
            reference+=double(std::log(denominator)+maximum-row[batch.targets[p]]);
        }
    }
    check(targets>0&&std::abs(sum/targets-reference/targets)<2e-6,"Weighted validation loss differs from independent CE");
    return sum/targets;
}
void tests(){
    const auto directory=std::filesystem::current_path()/("validation_unit_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(directory),"Output exists");
    ArticleDataset dataset;dataset.text_bytes=1000000;dataset.fingerprint="fixture-dataset";
    for(int i=0;i<8;++i)dataset.training.push_back({"train-"+std::to_string(i),"Texto reservado para entrenar "+std::to_string(i),DatasetSplit::training,std::uint64_t(i)});
    for(int i=0;i<120;++i)dataset.validation.push_back({"val-"+std::to_string(i),"Artículo de validación número "+std::to_string(i)+std::string(i%23,'x'),DatasetSplit::validation,std::uint64_t(i)*1000000/120});
    const BPETokenizer tokenizer(260);
    auto training=encode_articles(tokenizer,dataset.training),validation=encode_articles(tokenizer,dataset.validation);
    TextDataLoader loader(training,validation,8,4,91);
    const auto before=loader.state();
    auto catalog=make_validation_catalog(loader,validation_documents(dataset),dataset.fingerprint,"tokenizer","article-v1");
    ValidationOptions options;options.samples=50;
    auto selected=prepare_validation(loader,catalog,options,directory/"distributed.manifest");
    check(selected.windows.size()==50&&selected.articles==50&&selected.represented_regions==10,"Distributed article/region coverage");
    check(std::set<std::size_t>(selected.windows.begin(),selected.windows.end()).size()==50,"Duplicate selected window");
    check(!selected.loaded,"New manifest marked loaded");
    auto loaded=prepare_validation(loader,catalog,options,directory/"distributed.manifest");
    check(loaded.loaded&&loaded.windows==selected.windows&&loaded.fingerprint==selected.fingerprint,"Manifest does not reproduce selection");
    auto another=prepare_validation(loader,catalog,options,directory/"same-seed.manifest");
    check(another.windows==selected.windows&&another.fingerprint==selected.fingerprint,"Same seed not deterministic");
    options.seed=99;auto different=prepare_validation(loader,catalog,options,directory/"different.manifest");check(different.windows!=selected.windows,"Seed has no effect");
    rejects([&]{prepare_validation(loader,catalog,options,directory/"distributed.manifest");});
    options=selected.options;
    auto incompatible=catalog;incompatible.identity="different-dataset";
    rejects([&]{prepare_validation(loader,incompatible,options,directory/"distributed.manifest");});
    auto contaminated=validation_documents(dataset);contaminated.heldout[0].content_hash=contaminated.training_hashes[0];
    rejects([&]{make_validation_catalog(loader,contaminated,"fixture","tokenizer","article-v1");});
    contaminated=validation_documents(dataset);contaminated.heldout[0].id=contaminated.training_ids[0];
    rejects([&]{make_validation_catalog(loader,contaminated,"fixture","tokenizer","article-v1");});
    auto changed=validation;for(auto& doc:changed)for(std::size_t i=1;i+1<doc.ids.size();++i)doc.ids[i]=0;
    TextDataLoader different_content(training,changed,8,4,91);
    rejects([&]{prepare_validation(different_content,catalog,options,directory/"distributed.manifest");});
    std::filesystem::copy_file(directory/"distributed.manifest",directory/"tampered.manifest");
    {std::ofstream out(directory/"tampered.manifest",std::ios::app);out<<"unexpected";}
    rejects([&]{prepare_validation(loader,catalog,options,directory/"tampered.manifest");});
    check(file_fingerprint(directory/"distributed.manifest")==selected.fingerprint,"Loading overwrote manifest");
    options.mode="sequential";options.samples=5;
    auto legacy=prepare_validation(loader,catalog,options,directory/"legacy.manifest");
    check(legacy.windows==std::vector<std::size_t>({0,1,2,3,4,5,6,7}),"Historical prefix/batch rounding changed");
    options.mode="distributed";
    auto exact=prepare_validation(loader,catalog,options,directory/"exact.manifest");check(exact.windows.size()==5,"Distributed sample limit not exact");
    options.samples=loader.validation_sample_count()+10;
    auto all=prepare_validation(loader,catalog,options,directory/"all.manifest");check(all.windows.size()==loader.validation_sample_count(),"Small dataset not capped");
    rejects([&]{static_cast<void>(loader.validation_batch(std::vector<std::size_t>{loader.validation_sample_count()}));});
    const GPT model(260,8,2,1,16,8,17);
    const double first=evaluate(loader,exact,model),second=evaluate(loader,exact,model);check(std::abs(first-second)<1e-7,"Repeated evaluation loss changed");
    check(loader.state()==before,"Validation consumed training/validation sampler or RNG");
    TrainingState old_state{"corpus","tokenizer",1,0,before};
    save_training_state(directory/"old-state.data",old_state);auto restored=load_training_state(directory/"old-state.data");
    TextDataLoader continuation(training,validation,8,4,999);continuation.restore_state(restored.data);
    auto replay=prepare_validation(continuation,catalog,selected.options,directory/"distributed.manifest");
    check(replay.windows==selected.windows,"Existing state plus manifest changed evaluation");
    check(std::abs(evaluate(continuation,exact,model)-first)<1e-7,"Reloaded validation loss changed");
    const auto a=loader.next_batch(),b=continuation.next_batch();check(a->inputs==b->inputs&&a->targets==b->targets&&a->mask==b->mask,"Validation changed next training batch");
    loader.reset_epoch();continuation.reset_epoch();check(loader.state()==continuation.state(),"Validation changed future training shuffle");
    std::cout<<"PASS: deterministic distributed coverage, exact limits, strict separation, manifest content/identity, legacy prefix, unchanged training/RNG, old checkpoint state, repeated weighted CPU/CUDA loss="<<first<<'\n';
}
}
int main(int argc,char** argv){try{
    if(argc==4&&std::string_view(argv[1])=="--legacy-state"){
        check(!std::filesystem::exists(argv[3]),"Legacy output already exists");auto state=load_training_state(argv[2]);
        for(const auto* key:{"--validation-mode","--validation-seed","--validation-samples","--validation-manifest","validation_manifest_fingerprint"})state.configuration.erase(key);
        save_training_state(argv[3],state);
    }else{check(argc==1,"Unexpected arguments");tests();}
}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}}
