#include "mini_gpt/adamw.hpp"
#include "mini_gpt/training_state.hpp"
#include "mini_gpt/conversation.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace mini_gpt;
namespace {
void check(bool value,const char* reason){if(!value)throw std::runtime_error(reason);}
struct Checkpoint {
    GPT model;AdamW optimizer;TrainingState state;
    explicit Checkpoint(const std::filesystem::path& path):model(GPT::load(path)),
        optimizer(AdamW::load(path.parent_path()/(path.stem().string()+"_adamw"+path.extension().string()),model)),state(load_training_state(path.string()+".data")){}
};
void verify(const std::filesystem::path& source,const std::filesystem::path& zero_path,const std::filesystem::path& trained_path){
    GPT base=GPT::load(source);const auto source_state=load_training_state(source.string()+".data");
    Checkpoint zero(zero_path),trained(trained_path);const auto base_parameters=gpt_parameters(base);
    check(base.parameter_count().total()==zero.model.parameter_count().total() && base.max_seq_len()==zero.model.max_seq_len(),"Architecture changed at initialization");
    check(zero.optimizer.step_count()==0 && trained.optimizer.step_count()==2,"Fine-tuning counters did not reset/advance");
    check(zero.state.epoch==1 && zero.state.processed_tokens==0 && zero.state.data.training_cursor==0,"Fine-tuning inherited source sampler/counters");
    check(zero.state.configuration.at("initialization.model_fingerprint")==source_state.configuration.at("model_fingerprint"),"Source identity missing");
    check(zero.state.configuration.at("initialization.source_step")==source_state.configuration.at("optimizer_step"),"Source step provenance missing");
    check(!zero.state.configuration.contains("--init-from"),"Initialization flag incorrectly persisted as resumable argument");
    check(source_state.configuration.at("tokenizer_fingerprint")==zero.state.configuration.at("tokenizer_fingerprint"),"Tokenizer changed");
    bool changed=false,nonzero_moment=false;
    for(std::size_t p=0;p<base_parameters.size();++p) {
        const auto a=std::as_const(*base_parameters[p].parameter).data(),b=std::as_const(*zero.optimizer.parameters()[p].parameter).data();
        check(a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin()),"Pretrained weights changed before first update");
        for(float x:zero.optimizer.state(p).first_moment.data())check(x==0,"Source first moment inherited");
        for(float x:zero.optimizer.state(p).second_moment.data())check(x==0,"Source second moment inherited");
        auto updated=std::as_const(*trained.optimizer.parameters()[p].parameter).data();
        for(std::size_t i=0;i<b.size();++i){check(std::isfinite(updated[i]),"Trained weights not finite");changed|=updated[i]!=b[i];}
        for(float x:trained.optimizer.state(p).second_moment.data()){check(std::isfinite(x),"Moment not finite");nonzero_moment|=x>0;}
    }
    check(changed && nonzero_moment,"Smoke training did not propagate gradients/update parameters");
    check(trained.state.configuration.at("initialization.model_fingerprint")==zero.state.configuration.at("initialization.model_fingerprint"),"Resume lost initialization provenance");
    check(trained.state.data.training_cursor==2*std::stoull(zero.state.configuration.at("--batch-size")),"Sampler did not restart correctly");
    std::cout<<"PASS: all pretrained tensors exact before update; new AdamW all moments zero, step=0; after smoke step=2 finite moments and updated weights; source_step="<<source_state.configuration.at("optimizer_step")<<'\n'<<std::flush;
}
void fixture(const std::filesystem::path& dir){
    check(std::filesystem::is_directory(dir),"Fixture directory missing");check(!std::filesystem::exists(dir/"tokenizer.bpe"),"Fixture already exists");
    BPETokenizer(260).save(dir/"tokenizer.bpe");BPETokenizer(261).save(dir/"wrong.bpe");
    std::string answer;for(int j=0;j<12;++j)answer+="Respuesta de ejemplo para probar gradientes y datos. ";
    std::ofstream flat(dir/"source.jsonl"),trees(dir/"trees.jsonl");
    for(int i=0;i<30;++i){const auto n=std::to_string(i);flat<<"{\"id\":\"old"<<n<<"\",\"messages\":[{\"role\":\"user\",\"content\":\"Old topic "<<n<<"\"},{\"role\":\"assistant\",\"content\":\""<<answer<<"\"}]}\n";
        trees<<"{\"message_tree_id\":\"tree"<<n<<"\",\"prompt\":{\"message_id\":\"u"<<n<<"\",\"parent_id\":null,\"role\":\"prompter\",\"lang\":\"es\",\"text\":\"Pregunta "<<n<<"\",\"replies\":[{\"message_id\":\"a"<<n<<"\",\"parent_id\":\"u"<<n<<"\",\"role\":\"assistant\",\"lang\":\"es\",\"text\":\""<<answer<<"\",\"replies\":[]},{\"message_id\":\"b"<<n<<"\",\"parent_id\":\"u"<<n<<"\",\"role\":\"assistant\",\"lang\":\"es\",\"text\":\"Otra "<<answer<<"\",\"replies\":[]}]}}\n";}
}
void user_context_gradient(){
    const BPETokenizer tokenizer(260);Conversation c{"test",{{MessageRole::user,"Contexto del usuario"},{MessageRole::assistant,"Respuesta del asistente"}}};
    auto encoded=encode_conversation(tokenizer,c,true);TextDataLoader loader({encoded},{},256,1,42);const auto batch=loader.next_batch();
    GPT model(260,8,2,1,16,256,23);model.zero_grad();const auto loss=model.backward(batch->inputs,1,256,batch->targets,batch->mask);check(std::isfinite(loss),"Masked loss not finite");
    const auto grads=std::as_const(model).gradients().embedding.token_embeddings.data();double user=0,assistant=0;
    for(std::size_t j=0;j<8;++j){user+=std::abs(double(grads[BPETokenizer::user_id*8+j]));assistant+=std::abs(double(grads[BPETokenizer::assistant_id*8+j]));}
    check(user>0 && assistant>0,"Excluded user context did not participate in assistant gradients");
    for(std::size_t p=0;p<batch->targets.size();++p)if(batch->targets[p]==BPETokenizer::user_id)check(!batch->mask[p],"User role supervised");
    std::cout<<"PASS: assistant-only user context remains differentiable; user_embedding_gradient_l1="<<user<<'\n'<<std::flush;
}
void compare_resume(const std::filesystem::path& a_path,const std::filesystem::path& b_path){
    Checkpoint a(a_path),b(b_path);
    check(a.state.data==b.state.data,"Resume changed order, cursors or sampler RNG");
    check(a.optimizer.step_count()==b.optimizer.step_count()&&a.state.epoch==b.state.epoch&&a.state.processed_tokens==b.state.processed_tokens,"Resume counter mismatch");
    check(a.optimizer.config().learning_rate==b.optimizer.config().learning_rate,"Resume learning rate mismatch");
    double worst[3]{},error2[3]{},reference2[3]{};std::string worst_name[3];std::size_t worst_index[3]{};
    for(std::size_t p=0;p<a.optimizer.parameters().size();++p) {
        const Tensor* left[]={a.optimizer.parameters()[p].parameter,&a.optimizer.state(p).first_moment,&a.optimizer.state(p).second_moment};
        const Tensor* right[]={b.optimizer.parameters()[p].parameter,&b.optimizer.state(p).first_moment,&b.optimizer.state(p).second_moment};
        for(int kind=0;kind<3;++kind) {
            const auto x=left[kind]->data(),y=right[kind]->data();check(x.size()==y.size(),"Resume shape mismatch");
            for(std::size_t i=0;i<x.size();++i) {
                const auto error=std::abs(double(x[i])-y[i]);
                if(error>worst[kind]){worst[kind]=error;worst_name[kind]=a.optimizer.parameters()[p].name;worst_index[kind]=i;}
                error2[kind]+=error*error;reference2[kind]+=double(y[i])*y[i];
#ifdef MINI_GPT_ENABLE_CUDA
                check(std::isfinite(x[i])&&std::isfinite(y[i]),"Resume produced nonfinite values");
#else
                check(x[i]==y[i],"CPU resume not bit-identical");
#endif
            }
        }
    }
    std::cout<<"PASS resumed sampler/RNG exact; weights_max_abs="<<worst[0]<<" first_moment_max_abs="<<worst[1]<<" second_moment_max_abs="<<worst[2]<<'\n'<<std::flush;
    for(int k=0;k<3;++k)std::cout<<"resume_kind="<<k<<" relative_l2="<<std::sqrt(error2[k]/std::max(1e-40,reference2[k]))<<" worst_tensor="<<worst_name[k]<<" index="<<worst_index[k]<<'\n'<<std::flush;
#ifdef MINI_GPT_ENABLE_CUDA
    // Atomic-reduction roundoff in a nearly zero gradient can change Adam's
    // epsilon-sensitive update. Compare moments and global relative errors,
    // while bounding weight changes by at most two effective LR updates.
    check(worst[0]<4.1*a.optimizer.config().learning_rate+1e-6&&std::sqrt(error2[0]/reference2[0])<1e-5,"Resume weight mismatch");
    check(std::sqrt(error2[1]/std::max(1e-40,reference2[1]))<1e-4&&std::sqrt(error2[2]/std::max(1e-40,reference2[2]))<1e-4,"Resume moment mismatch");
#endif
}
}
int main(int argc,char** argv){try{
    if(argc==3 && std::string_view(argv[1])=="--fixture")fixture(argv[2]);
    else if(argc==5 && std::string_view(argv[1])=="--verify")verify(argv[2],argv[3],argv[4]);
    else if(argc==4 && std::string_view(argv[1])=="--compare-resume")compare_resume(argv[2],argv[3]);
    else {check(argc==1,"Unexpected test arguments");user_context_gradient();}
}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}}
