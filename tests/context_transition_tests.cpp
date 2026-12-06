#include "mini_gpt/adamw.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/training_state.hpp"
#include "mini_gpt/validation.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#ifdef MINI_GPT_ENABLE_PARQUET
#include <duckdb.h>
#endif

namespace {
using namespace mini_gpt;
void check(bool good, const char* reason) { if (!good) throw std::runtime_error(reason); }
double difference(std::span<const float> a, std::span<const float> b) {
    check(a.size() == b.size(), "Tensor sizes differ");
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(double(a[i])-b[i]));
    return worst;
}
struct Checkpoint {
    GPT model;
    AdamW optimizer;
    TrainingState state;
    explicit Checkpoint(const std::filesystem::path& path)
        : model(GPT::load(path)), optimizer(AdamW::load(path.parent_path()/(path.stem().string()+"_adamw"+path.extension().string()),model)),
          state(load_training_state(path.string()+".data")) {
        check(file_fingerprint(path)==state.configuration.at("model_fingerprint"),"Saved model identity mismatch");
        check(std::to_string(optimizer.step_count())==state.configuration.at("optimizer_step"),"Saved optimizer step mismatch");
    }
};
double compare_models_and_optimizers(const Checkpoint& a, const Checkpoint& b, double tolerance) {
    check(a.model.parameter_count().total()==b.model.parameter_count().total() && a.model.max_seq_len()==b.model.max_seq_len(),"Architecture changed");
    const auto& ac=a.optimizer.config(); const auto& bc=b.optimizer.config();
    check(ac.learning_rate==bc.learning_rate && ac.beta1==bc.beta1 && ac.beta2==bc.beta2 && ac.epsilon==bc.epsilon && ac.weight_decay==bc.weight_decay,"AdamW configuration changed");
    check(a.optimizer.step_count()==b.optimizer.step_count(),"AdamW counter changed");
    check(a.optimizer.parameters().size()==b.optimizer.parameters().size(),"Parameter list changed");
    double worst=0;
    for(std::size_t i=0;i<a.optimizer.parameters().size();++i) {
        const auto& ap=a.optimizer.parameters()[i];const auto& bp=b.optimizer.parameters()[i];
        check(ap.name==bp.name && ap.weight_decay==bp.weight_decay,"AdamW parameter binding changed");
        worst=std::max(worst,difference(std::as_const(*ap.parameter).data(),std::as_const(*bp.parameter).data()));
        worst=std::max(worst,difference(a.optimizer.state(i).first_moment.data(),b.optimizer.state(i).first_moment.data()));
        worst=std::max(worst,difference(a.optimizer.state(i).second_moment.data(),b.optimizer.state(i).second_moment.data()));
    }
    check(worst<=tolerance,"Weights/moments differ beyond tolerance");return worst;
}
void check_transition(const Checkpoint& base,const Checkpoint& zero,const Checkpoint& trained) {
    check(compare_models_and_optimizers(base,zero,0)==0,"Transition reset weights or moments");
    check(base.state.configuration.at("--context-length")=="128" && zero.state.configuration.at("--context-length")=="256","Effective context not persisted");
    check(!zero.state.configuration.contains("--change-context-length"),"One-shot transition was persisted as a CLI argument");
    check(zero.state.configuration.at("context_change.sampler")=="restart-seed-v1","Reset policy not persisted");
    check(zero.state.configuration.at("context_change.source_model")==base.state.configuration.at("model_fingerprint"),"Transition ancestry missing");
    check(zero.state.epoch==1 && zero.state.data.training_cursor==0 && zero.state.data.validation_cursor==0,"Sampler not restarted");
    check(zero.state.processed_tokens==base.state.processed_tokens,"Lifetime token counter reset");
    for(const auto* key:{"dataset_fingerprint","tokenizer_fingerprint","--split-seed","--validation-ratio","--test-ratio","--batch-size","--seed","template"})
        check(base.state.configuration.at(key)==zero.state.configuration.at(key),"Transition changed dataset/partitions/configuration");
    check(base.state.configuration.at("--validation-manifest")!=zero.state.configuration.at("--validation-manifest"),"Old manifest reused");
    check(base.state.configuration.at("validation_manifest_fingerprint")!=zero.state.configuration.at("validation_manifest_fingerprint"),"Validation manifest identity unchanged");
    check(trained.optimizer.step_count()==base.optimizer.step_count()+2,"Training did not continue from saved AdamW counter");
    check(trained.state.processed_tokens>zero.state.processed_tokens && trained.state.data.training_cursor==2*std::stoull(zero.state.configuration.at("--batch-size")),"New sampler did not advance correctly");
    check(trained.state.configuration.at("context_change.source_model")==zero.state.configuration.at("context_change.source_model"),"Strict resume lost transition ancestry");
    const auto dim=base.model.embedding_dim();
    const auto before=zero.model.embedding().positional_embeddings().data(),after=trained.model.embedding().positional_embeddings().data();
    const auto first=trained.optimizer.state(1).first_moment.data(),second=trained.optimizer.state(1).second_moment.data();
    for(std::size_t p=128;p<256;++p) {
        bool changed=false,nonzero_first=false,nonzero_second=false;
        for(std::size_t j=0;j<dim;++j) {const auto k=p*dim+j;changed|=before[k]!=after[k];nonzero_first|=first[k]!=0;nonzero_second|=second[k]>0;}
        check(changed && nonzero_first && nonzero_second,"An upper positional row did not learn");
    }
    std::cout<<"PASS: exact weights/all AdamW moments/config/step at transition; all 128 upper positional rows updated; step="<<trained.optimizer.step_count()<<'\n'<<std::flush;
}
void verify_cli(const std::filesystem::path& dir) {
    const Checkpoint base(dir/"base.bin"),zero(dir/"zero.bin"),two(dir/"two.bin"),split(dir/"split.bin"),strict(dir/"strict.bin");
    check_transition(base,zero,two);
    check(strict.optimizer.step_count()==base.optimizer.step_count()+1 && strict.state.data.training_cursor==base.state.data.training_cursor+2,"Ordinary resume changed sampler behavior");
    check(two.state.data==split.state.data && two.state.processed_tokens==split.state.processed_tokens && two.state.epoch==split.state.epoch,"Split continuation changed sampling or counters");
    const auto error=compare_models_and_optimizers(two,split,2e-6);
    cli::Arguments args{"verify"};restore_configuration_arguments(args,zero.state.configuration);
    const auto input=dataset_input(args,zero.state.corpus_path);const auto tokenizer=BPETokenizer::load(zero.state.tokenizer_path);
    std::vector<TokenizedConversation> training,validation;ValidationDocuments documents;
    if(input.parquet) {const auto dataset=load_parquet_dataset(input.options,input.articles);documents=validation_documents(dataset);training=encode_articles(tokenizer,dataset.training);validation=encode_articles(tokenizer,dataset.validation);}
    else {const auto dataset=load_conversation_dataset(input.options);documents=validation_documents(dataset);training=encode_conversations(tokenizer,dataset.training,false);validation=encode_conversations(tokenizer,dataset.validation,false);}
    TextDataLoader expected(std::move(training),std::move(validation),256,2,42);
    check(expected.state()==zero.state.data,"New sampler does not match deterministic fresh construction");
    auto catalog=make_validation_catalog(expected,std::move(documents),zero.state.configuration.at("dataset_fingerprint"),zero.state.configuration.at("tokenizer_fingerprint"),zero.state.configuration.at("template")+":assistant-only=0");
    ValidationOptions options;options.samples=7;options.seed=42;
    const auto manifest=prepare_validation(expected,catalog,options,zero.state.configuration.at("--validation-manifest"));
    check(manifest.loaded && manifest.windows.size()==7 && manifest.articles==7,"New held-out selection is not reproducible/separate");
    std::cout<<"PASS: rebuilt sampler and manifest, strict resume, continuous vs split weights/moments max_abs="<<error<<'\n'<<std::flush;
}
void fixture(const std::filesystem::path& dir) {
    check(std::filesystem::is_directory(dir),"Fixture directory missing");
    check(!std::filesystem::exists(dir/"tokenizer.bpe"),"Fixture already exists");BPETokenizer(260).save(dir/"tokenizer.bpe");
    std::ofstream json(dir/"articles.jsonl");
    std::string body;for(int n=0;n<60;++n)body+="Texto largo abcdefghijklmnopqrstuvwxyz 0123456789. ";
    for(int i=0;i<60;++i)json<<"{\"id\":\"id-"<<i<<"\",\"messages\":[{\"role\":\"user\",\"content\":\"Tema "<<i<<"\"},{\"role\":\"assistant\",\"content\":\""<<body<<"\"}]}\n";
#ifdef MINI_GPT_ENABLE_PARQUET
    duckdb_database db{};duckdb_connection connection{};check(duckdb_open(nullptr,&db)==DuckDBSuccess,"Fixture database");check(duckdb_connect(db,&connection)==DuckDBSuccess,"Fixture connection");
    std::string path=(std::filesystem::absolute(dir)/"articles.parquet").generic_string();std::string quoted;
    for(char c:path){quoted+=c;if(c=='\'')quoted+=c;}
    const auto sql="COPY (SELECT 'id-'||i AS id, 'Article number '||i||repeat(' Texto largo abcdefghijklmnopqrstuvwxyz 0123456789.',60) AS text FROM range(60) t(i)) TO '"+quoted+"' (FORMAT PARQUET, COMPRESSION ZSTD)";
    duckdb_result result{};const auto status=duckdb_query(connection,sql.c_str(),&result);const std::string error=status==DuckDBSuccess?"":duckdb_result_error(&result);
    duckdb_destroy_result(&result);duckdb_disconnect(&connection);duckdb_close(&db);check(status==DuckDBSuccess,error.c_str());
#endif
}
void positional_gradient_test() {
    const BPETokenizer tokenizer(260);ArticleDataset dataset;dataset.training.push_back({"a",std::string(900,'x'),DatasetSplit::training});
    auto training=encode_articles(tokenizer,dataset.training);TextDataLoader old(training,{},128,1,42),next(training,{},256,1,42);
    GPT model(260,8,2,1,16,256,13);AdamWConfig config;config.learning_rate=.0007F;config.weight_decay=.1F;AdamW optimizer(model,config);
    const auto a=old.next_batch();model.zero_grad();model.backward(a->inputs,1,128,a->targets,a->mask);optimizer.step();
    const auto& view=std::as_const(model);const auto before=view.embedding().positional_embeddings().data();std::vector<float> saved(before.begin(),before.end());
    for(std::size_t i=128*8;i<256*8;++i)check(optimizer.state(1).first_moment.data()[i]==0 && optimizer.state(1).second_moment.data()[i]==0,"128 trained upper positions");
    const auto b=next.next_batch();model.zero_grad();const float loss=model.backward(b->inputs,1,256,b->targets,b->mask);check(std::isfinite(loss),"256 loss not finite");
    clip_gradients(optimizer.parameters(),1);const auto gradient=std::as_const(model).gradients().embedding.positional_embeddings.data();std::vector<float> expected(saved);
    for(std::size_t i=128*8;i<256*8;++i) {const double m=(1-double(config.beta1))*gradient[i],v=(1-double(config.beta2))*double(gradient[i])*gradient[i];expected[i]=static_cast<float>(saved[i]-config.learning_rate*((m/(1-std::pow(double(config.beta1),2)))/(std::sqrt(v/(1-std::pow(double(config.beta2),2)))+config.epsilon)+config.weight_decay*saved[i]));}
    optimizer.step();const auto after=view.embedding().positional_embeddings().data();double worst=0;
    for(std::size_t p=128;p<256;++p){double gnorm=0;bool learned=false;for(std::size_t j=0;j<8;++j){const auto i=p*8+j;gnorm+=double(gradient[i])*gradient[i];const double decay_only=saved[i]*(1-double(config.learning_rate)*config.weight_decay);learned|=std::abs(double(after[i])-decay_only)>1e-7;worst=std::max(worst,std::abs(double(after[i])-expected[i]));}check(gnorm>0 && learned,"An upper row received no gradient-driven update");}
    check(worst<2e-7,"Upper position AdamW differs from independent update");
    std::cout<<"PASS: gradients and independent AdamW for rows 128..255; max_abs="<<worst<<'\n'<<std::flush;
}
}
int main(int argc,char** argv) {try {
    if(argc==3 && std::string_view(argv[1])=="--fixture")fixture(argv[2]);
    else if(argc==3 && std::string_view(argv[1])=="--verify-cli")verify_cli(argv[2]);
    else if(argc==5 && std::string_view(argv[1])=="--verify-real") {const Checkpoint base(argv[2]),zero(argv[3]),trained(argv[4]);check_transition(base,zero,trained);}
    else {check(argc==1,"Unexpected test arguments");positional_gradient_test();}
}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}}
