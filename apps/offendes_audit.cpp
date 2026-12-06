#include "audit_reference.hpp"
#include "mini_gpt/adamw.hpp"
#include "mini_gpt/cli.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/training_state.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <utility>

namespace {
using namespace mini_gpt;
void check(bool ok,const std::string& reason){if(!ok)throw std::runtime_error(reason);}
struct Difference {
    double maximum=0,squared_error=0,squared_reference=0;std::size_t count=0,changed=0;
    void add(double actual,double reference){check(std::isfinite(actual)&&std::isfinite(reference),"Nonfinite audit value");
        maximum=std::max(maximum,std::abs(actual-reference));squared_error+=(actual-reference)*(actual-reference);
        squared_reference+=reference*reference;++count;changed+=actual!=reference;}
    double relative_l2()const{return std::sqrt(squared_error/std::max(1e-40,squared_reference));}
};
std::filesystem::path optimizer_path(const std::filesystem::path& model){return model.parent_path()/(model.stem().string()+"_adamw"+model.extension().string());}
void coverage(const BPETokenizer& tokenizer,const ArticleDataset& dataset,std::size_t context) {
    for(const auto& [name,articles]:std::initializer_list<std::pair<const char*,const std::vector<Article>*>>{
        {"train",&dataset.training},{"validation",&dataset.validation},{"test",&dataset.test}}) {
        auto tokens=encode_articles(tokenizer,*articles);TextDataLoader loader(tokens,tokens,context,4,42,false);
        std::size_t windows=0,supervised=0,real=0,ends=0,long_docs=0;
        for(std::size_t doc=0;doc<tokens.size();++doc) {
            const auto& ids=tokens[doc].ids;long_docs+=ids.size()-1>context;
            check(tokenizer.decode(std::span(ids).subspan(1,ids.size()-2))==(*articles)[doc].text,"Byte roundtrip failed");
            for(std::size_t i=1;i+1<ids.size();++i)check(ids[i]<256||ids[i]>=260,"Ordinary text became a control token");
            std::vector<unsigned> visits(ids.size());std::size_t target=1;
            while(target<ids.size()) {
                const auto start=target==1?0:target-1-context/2,end=std::min(ids.size()-1,start+context);
                const auto window=loader.validation_window(windows);check(window.document==doc&&window.input_start==start&&window.first_target==target&&window.length==end-start,"Window descriptor mismatch");
                const std::size_t selected[]={windows++};const auto batch=loader.validation_batch(selected);
                for(std::size_t p=0;p<context;++p) {
                    if(p>=end-start){check(!batch.mask[p],"Padding supervised");continue;}
                    check(batch.inputs[p]==ids[start+p]&&batch.targets[p]==ids[start+p+1],"Target shift/boundary mismatch");++real;
                    const bool active=start+p+1>=target;check(bool(batch.mask[p])==active,"Overlap mask mismatch");
                    if(active){++visits[start+p+1];++supervised;ends+=batch.targets[p]==BPETokenizer::end_id;}
                }
                target=end+1;
            }
            for(std::size_t i=1;i<visits.size();++i)check(visits[i]==1,"Lost or duplicate target");
        }
        check(windows==loader.validation_sample_count()&&ends==tokens.size(),"Coverage incomplete");
        std::cout<<"COVERAGE "<<name<<" documents="<<tokens.size()<<" long_documents="<<long_docs<<" windows="<<windows<<" supervised="<<supervised
            <<" overlap_excluded="<<real-supervised<<" padding="<<windows*context-real<<" supervised_end="<<ends<<" every_target_once=1\n"<<std::flush;
    }
}
}
int main(int argc,char** argv){try{
    using namespace mini_gpt;
    const auto args=cli::collect_arguments(argc,argv);cli::validate(args,{"--forward-only"},{"--zero","--step-one","--logits-output","--reference"});
    const std::filesystem::path zero=cli::required(args,"--zero");const auto state=load_training_state(zero.string()+".data");
    GPT model=GPT::load(zero);AdamW opt=AdamW::load(optimizer_path(zero),model);check(opt.step_count()==0,"Expected fresh stage at step zero");
    for(std::size_t p=0;p<opt.parameters().size();++p)for(const auto* moment:{&opt.state(p).first_moment,&opt.state(p).second_moment})
        for(float x:moment->data())check(x==0,"Initial AdamW moment not zero");
    cli::Arguments restored{"audit"};restore_configuration_arguments(restored,state.configuration);
    const auto input=dataset_input(restored,state.corpus_path);check(input.tsv,"Expected TSV state");const auto dataset=load_tsv_dataset(input.options,input.comments);
    check(dataset.documents.fingerprint==state.configuration.at("dataset_fingerprint"),"Dataset identity changed");
    const auto tokenizer=BPETokenizer::load(state.tokenizer_path);check(file_fingerprint(state.tokenizer_path)==state.configuration.at("tokenizer_fingerprint"),"Tokenizer changed");
    const auto context=std::stoull(state.configuration.at("--context-length")),batch_size=std::stoull(state.configuration.at("--batch-size"));
    coverage(tokenizer,dataset.documents,context);
    TextDataLoader loader(encode_articles(tokenizer,dataset.documents.training),encode_articles(tokenizer,dataset.documents.validation),context,batch_size);
    loader.restore_state(state.data);const auto full=loader.next_batch();check(full.has_value(),"First batch missing");
    // Right padding cannot influence earlier valid positions in a causal decoder.
    // Trim only the common trailing padding to bound CPU reference cost.
    std::size_t length=1;
    for(std::size_t b=0;b<full->batch_size;++b)for(std::size_t t=0;t<context;++t)if(full->mask[b*context+t])length=std::max(length,t+1);
    SequenceBatch batch;batch.batch_size=full->batch_size;batch.seq_len=length;
    for(std::size_t b=0;b<full->batch_size;++b)for(std::size_t t=0;t<length;++t) {
        const auto p=b*context+t;batch.inputs.push_back(full->inputs[p]);batch.targets.push_back(full->targets[p]);batch.mask.push_back(full->mask[p]);
    }
    const auto logits=model.forward(batch.inputs,batch.batch_size,length);const auto oracle=audit_reference::cross_entropy(logits,batch.targets,batch.mask);
    const auto loss=cross_entropy(logits,batch.targets,batch.mask);
    check(std::abs(loss-oracle.mean)<1e-5,"Real checkpoint loss disagrees with independent CE");
    std::cout<<std::setprecision(12)<<"FIRST_BATCH original_context="<<context<<" trimmed_context="<<length<<" supervised="<<oracle.count
        <<" original_padding_or_overlap="<<full->inputs.size()-oracle.count<<" loss="<<loss<<" oracle="<<oracle.mean<<" error="<<std::abs(loss-oracle.mean)<<'\n'<<std::flush;
    const auto output=cli::value(args,"--logits-output","");
    if(!output.empty()) {
        cli::require_output_file(output,false);std::ofstream file(output,std::ios::binary);const auto values=logits.data();
        file.write(reinterpret_cast<const char*>(values.data()),static_cast<std::streamsize>(values.size_bytes()));check(bool(file),"Logit snapshot write failed");
    }
    const auto reference=cli::value(args,"--reference","");
    if(!reference.empty()) {
        std::ifstream file(reference,std::ios::binary);check(bool(file),"Missing logit reference");Difference diff;
        for(float value:logits.data()){float expected;file.read(reinterpret_cast<char*>(&expected),sizeof expected);check(bool(file),"Truncated logit reference");diff.add(value,expected);}
        check(file.peek()==std::char_traits<char>::eof(),"Logit reference shape mismatch");
        std::cout<<"LOGITS max_abs="<<diff.maximum<<" relative_l2="<<diff.relative_l2()<<'\n'<<std::flush;
        check(diff.maximum<0.002&&diff.relative_l2()<1e-4,"Real-model CPU/CUDA logit disagreement");
    }
    if(cli::has(args,"--forward-only")) {
        // Compare the production untrimmed CUDA/CPU path too; padding must not
        // alter valid logits or token-normalized loss.
        const auto untrimmed=model.forward(full->inputs,full->batch_size,context);Difference padding;
        const auto a=untrimmed.data(),b=logits.data();
        for(std::size_t row=0;row<batch.batch_size;++row)for(std::size_t t=0;t<length;++t)if(batch.mask[row*length+t])
            for(std::size_t v=0;v<model.vocab_size();++v)padding.add(a[(row*context+t)*model.vocab_size()+v],b[(row*length+t)*model.vocab_size()+v]);
        const auto full_loss=cross_entropy(untrimmed,full->targets,full->mask);
        std::cout<<"PADDING full_loss="<<full_loss<<" max_valid_logit_difference="<<padding.maximum<<'\n'<<std::flush;
        check(padding.maximum<0.002&&std::abs(full_loss-loss)<1e-5,"Trailing padding changes causal predictions");return 0;
    }
    const std::filesystem::path one=cli::required(args,"--step-one");GPT updated=GPT::load(one);AdamW gpu=AdamW::load(optimizer_path(one),updated);
    const auto after=load_training_state(one.string()+".data");check(gpu.step_count()==1&&after.data==loader.state(),"Step-one sampler/counter mismatch");
    check(gpu.config().learning_rate==opt.config().learning_rate&&gpu.config().weight_decay==opt.config().weight_decay,"Optimizer configuration mismatch");
    model.zero_grad();const auto backward_loss=model.backward(batch.inputs,batch.batch_size,length,batch.targets,batch.mask);
    check(std::abs(backward_loss-loss)<1e-5,"Forward/backward loss differs");const double norm=clip_gradients(opt.parameters(),std::stod(state.configuration.at("--clip")));
    const auto clipped=gradient_global_norm(opt.parameters());check(std::isfinite(norm)&&norm>0&&clipped<=1.00001,"Invalid gradient/clipping norm");
    std::cout<<"GRADIENT norm_before_clip="<<norm<<" norm_after_clip="<<clipped<<'\n'<<std::flush;
    Difference gradient;
    for(std::size_t p=0;p<opt.parameters().size();++p) {
        Difference tensor;const auto grad=std::as_const(*opt.parameters()[p].gradient).data(),moment=gpu.state(p).first_moment.data();double norm2=0;
        for(std::size_t i=0;i<grad.size();++i){const double recovered=moment[i]/(1.0-double(gpu.config().beta1));tensor.add(recovered,grad[i]);gradient.add(recovered,grad[i]);norm2+=double(grad[i])*grad[i];}
        std::cout<<"TENSOR "<<opt.parameters()[p].name<<" gradient_norm="<<std::sqrt(norm2)<<" cuda_recovered_max_abs="<<tensor.maximum<<" relative_l2="<<tensor.relative_l2()<<'\n';
    }
    check(gradient.maximum<1e-4&&gradient.relative_l2()<0.001,"Real-model CPU/CUDA clipped gradients disagree");
    // Verify the saved CUDA update independently, using its saved moments and
    // the unchanged step-zero weights. This avoids Adam's near-zero-gradient
    // sensitivity obscuring an optimizer formula or learning-rate error.
    Difference adam_formula;
    for(std::size_t p=0;p<opt.parameters().size();++p) {
        const auto before=std::as_const(*opt.parameters()[p].parameter).data(),actual=std::as_const(*gpu.parameters()[p].parameter).data();
        const auto m=gpu.state(p).first_moment.data(),v=gpu.state(p).second_moment.data();const auto& config=gpu.config();
        for(std::size_t i=0;i<before.size();++i) {
            const double corrected_m=m[i]/(1.0-double(config.beta1)),corrected_v=v[i]/(1.0-double(config.beta2));
            const double decay=opt.parameters()[p].weight_decay?double(config.learning_rate)*config.weight_decay*before[i]:0;
            const double expected=before[i]-double(config.learning_rate)*corrected_m/(std::sqrt(corrected_v)+config.epsilon)-decay;
            adam_formula.add(actual[i],expected);
        }
    }
    std::cout<<"CUDA_ADAM_FORMULA coordinates="<<adam_formula.count<<" max_abs="<<adam_formula.maximum<<" relative_l2="<<adam_formula.relative_l2()<<'\n'<<std::flush;
    check(adam_formula.maximum<3e-7&&adam_formula.relative_l2()<1e-6,"Saved CUDA AdamW update violates independent formula");
    opt.step();Difference weights,first,second;std::size_t changed=0,large_weight_differences=0;
    std::string sensitive_tensor;double sensitive_cpu_gradient=0,sensitive_cuda_gradient=0;
    for(std::size_t p=0;p<opt.parameters().size();++p) {
        const auto a=std::as_const(*opt.parameters()[p].parameter).data(),b=std::as_const(*gpu.parameters()[p].parameter).data();
        const auto m=opt.state(p).first_moment.data(),gm=gpu.state(p).first_moment.data(),v=opt.state(p).second_moment.data(),gv=gpu.state(p).second_moment.data();
        const auto grad=std::as_const(*opt.parameters()[p].gradient).data();
        for(std::size_t i=0;i<a.size();++i){
            if(std::abs(double(b[i])-a[i])>weights.maximum){sensitive_tensor=opt.parameters()[p].name;sensitive_cpu_gradient=grad[i];sensitive_cuda_gradient=gm[i]/(1.0-double(gpu.config().beta1));}
            weights.add(b[i],a[i]);first.add(gm[i],m[i]);second.add(gv[i],v[i]);changed+=gm[i]!=0;large_weight_differences+=std::abs(double(b[i])-a[i])>1e-6;
        }
    }
    std::cout<<"STEP_ONE parameters="<<weights.count<<" nonzero_first_moment="<<changed<<" gradient_max_abs="<<gradient.maximum<<" gradient_relative_l2="<<gradient.relative_l2()
        <<" weight_max_abs="<<weights.maximum<<" weight_relative_l2="<<weights.relative_l2()<<" weight_differences_over_1e-6="<<large_weight_differences
        <<" first_moment_max_abs="<<first.maximum<<" second_moment_max_abs="<<second.maximum<<'\n'<<std::flush;
    std::cout<<"ADAM_SENSITIVITY tensor="<<sensitive_tensor<<" cpu_gradient="<<sensitive_cpu_gradient<<" cuda_gradient="<<sensitive_cuda_gradient
        <<" epsilon="<<opt.config().epsilon<<'\n'<<std::flush;
    // Adam's epsilon makes updates of gradients near zero sensitive to tiny
    // FP32 sign changes. Bound the weight difference by 2*LR plus rounding;
    // the stronger checks above compare the gradients and moments directly.
    check(weights.maximum<2.01*opt.config().learning_rate+1e-6&&weights.relative_l2()<1e-4&&changed>0,"CPU/CUDA updated weights disagree");
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
