#include "mini_gpt/adamw.hpp"
#include "mini_gpt/conversation.hpp"
#include "mini_gpt/training_state.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace mini_gpt;
void check(bool good,const char* why){if(!good)throw std::runtime_error(why);}
void near(double actual,double expected,double tolerance,const char* why){check(std::isfinite(actual)&&std::isfinite(expected)&&std::abs(actual-expected)<=tolerance,why);}
std::vector<float> values(const Tensor& tensor){return {tensor.data().begin(),tensor.data().end()};}
void same_moments(const AdamW& a,const AdamW& b,double tolerance){
    check(a.parameter_count()==b.parameter_count(),"parameter binding count changed");
    for(std::size_t p=0;p<a.parameter_count();++p)
        for(const auto pair:{std::pair{&a.state(p).first_moment,&b.state(p).first_moment},std::pair{&a.state(p).second_moment,&b.state(p).second_moment}}){
            check(pair.first->shape()==pair.second->shape(),"moment shape changed");
            for(std::size_t i=0;i<pair.first->size();++i)near(pair.first->data()[i],pair.second->data()[i],tolerance,"moments not preserved");
        }
}
void same_hyperparameters(const AdamWConfig& a,const AdamWConfig& b){
    check(a.beta1==b.beta1&&a.beta2==b.beta2&&a.epsilon==b.epsilon&&a.weight_decay==b.weight_decay,"non-LR hyperparameters changed");
}
struct Scalars {
    Tensor weight=Tensor({2},{1.5F,-0.75F}),norm=Tensor({1},{0.8F});
    Tensor weight_gradient=Tensor({2},{0.2F,-0.4F}),norm_gradient=Tensor({1},{0.1F});
    AdamWParameters bindings(){return {{&weight,&weight_gradient,true,"weight"},{&norm,&norm_gradient,false,"norm"}};}
    void next_gradients(){weight_gradient.data()[0]=0.7F;weight_gradient.data()[1]=-0.1F;norm_gradient.data()[0]=0.35F;}
};
std::vector<double> expected_update(const AdamW& optimizer){
    const auto c=optimizer.config();const auto step=optimizer.step_count()+1;
    std::vector<double> expected;
    for(std::size_t p=0;p<optimizer.parameter_count();++p){
        const auto& binding=optimizer.parameters()[p];const Tensor& weight=*binding.parameter;const Tensor& gradient=*binding.gradient;
        for(std::size_t i=0;i<weight.size();++i){
            const double g=gradient.data()[i],b1=c.beta1,b2=c.beta2;
            const double m=b1*optimizer.state(p).first_moment.data()[i]+(1-b1)*g;
            const double v=b2*optimizer.state(p).second_moment.data()[i]+(1-b2)*g*g;
            const double adam=(m/(1-std::pow(b1,double(step))))/(std::sqrt(v/(1-std::pow(b2,double(step))))+c.epsilon);
            expected.push_back(weight.data()[i]-c.learning_rate*(adam+(binding.weight_decay?c.weight_decay*weight.data()[i]:0)));
        }
    }return expected;
}
void check_update(const AdamW& optimizer,const std::vector<double>& expected){
    std::size_t index=0;
    for(const auto& binding:optimizer.parameters()){const Tensor& weight=*binding.parameter;for(float actual:weight.data())near(actual,expected.at(index++),3e-7,"effective learning rate not applied to AdamW update");}
    check(index==expected.size(),"update size mismatch");
}
void unit_test(){
    const auto directory=std::filesystem::current_path()/("resume_lr_unit_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(directory),"test directory already exists");
    Scalars original;AdamWConfig config;config.learning_rate=.03F;config.beta1=.8F;config.beta2=.95F;config.epsilon=1e-7F;config.weight_decay=.1F;
    AdamW initial(original.bindings(),config);initial.step();original.weight_gradient.data()[0]=-.3F;initial.step();initial.save(directory/"original.bin");
    Scalars kept=original,changed=original;kept.next_gradients();changed.next_gradients();
    auto keep=AdamW::load(directory/"original.bin",kept.bindings());auto override=AdamW::load(directory/"original.bin",changed.bindings());
    check(keep.config().learning_rate==.03F&&keep.step_count()==2,"load without override lost stored LR/step");same_moments(initial,keep,0);
    const auto weights=values(changed.weight),norm=values(changed.norm),gradients=values(changed.weight_gradient);const auto bindings=override.parameters();
    override.set_learning_rate(.02F);
    check(override.config().learning_rate==.02F&&override.step_count()==2,"setter changed rate incorrectly or reset step");same_hyperparameters(override.config(),config);same_moments(initial,override,0);
    check(values(changed.weight)==weights&&values(changed.norm)==norm&&values(changed.weight_gradient)==gradients,"setter changed weights/gradients");
    for(std::size_t p=0;p<bindings.size();++p)check(bindings[p].parameter==override.parameters()[p].parameter&&bindings[p].gradient==override.parameters()[p].gradient&&bindings[p].weight_decay==override.parameters()[p].weight_decay,"setter changed parameter bindings");
    for(float bad:{-.01F,std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}){
        bool rejected=false;try{override.set_learning_rate(bad);}catch(const std::invalid_argument&){rejected=true;}
        check(rejected&&override.config().learning_rate==.02F&&override.step_count()==2,"invalid LR modified optimizer");same_moments(initial,override,0);
    }
    override.set_learning_rate(0);check(override.config().learning_rate==0,"zero LR no longer supported by AdamW");override.set_learning_rate(.02F);
    const auto expected_kept=expected_update(keep),expected_changed=expected_update(override);
    keep.step();override.step();check_update(keep,expected_kept);check_update(override,expected_changed);same_moments(keep,override,0);
    check(keep.step_count()==3&&override.step_count()==3,"step counter not continued");check(values(kept.weight)!=values(changed.weight),"new LR changed only display/config, not parameters");
    override.save(directory/"changed.bin");Scalars reloaded=changed;auto persisted=AdamW::load(directory/"changed.bin",reloaded.bindings());
    check(persisted.config().learning_rate==.02F&&persisted.step_count()==3,"override not saved in checkpoint");same_moments(override,persisted,0);same_hyperparameters(override.config(),persisted.config());
    const auto expected_next=expected_update(persisted);override.step();persisted.step();check_update(persisted,expected_next);same_moments(override,persisted,0);
    check(values(changed.weight)==values(reloaded.weight)&&values(changed.norm)==values(reloaded.norm),"save/load changed following updates");
    std::cout<<"PASS: no-override LR, validated setter, preserved weights/moments/bindings/steps, numerical AdamW and weight decay, effective saved LR\n";
}
void cli_test(const std::filesystem::path& directory){
    auto base=GPT::load(directory/"base.bin"),kept=GPT::load(directory/"keep.bin"),changed=GPT::load(directory/"override.bin"),inherited=GPT::load(directory/"inherited.bin");
    auto original=AdamW::load(directory/"base_adamw.bin",base),keep=AdamW::load(directory/"keep_adamw.bin",kept),override=AdamW::load(directory/"override_adamw.bin",changed),next=AdamW::load(directory/"inherited_adamw.bin",inherited);
    check(original.config().learning_rate==.0007F&&keep.config().learning_rate==.0007F,"CLI without --lr changed stored rate");
    check(override.config().learning_rate==.0002F&&next.config().learning_rate==.0002F,"CLI explicit/saved LR ignored");
    check(original.step_count()==3&&keep.step_count()==4&&override.step_count()==4&&next.step_count()==5,"CLI reset/mis-saved step count");
    same_hyperparameters(original.config(),keep.config());same_hyperparameters(original.config(),override.config());same_hyperparameters(original.config(),next.config());same_moments(keep,override,1e-6);
    double largest_delta=0,largest_scaling_error=0;
    const double ratio=double(override.config().learning_rate)/keep.config().learning_rate;
    for(std::size_t p=0;p<original.parameter_count();++p){
        const Tensor& before=*original.parameters()[p].parameter;const Tensor& a=*keep.parameters()[p].parameter;const Tensor& b=*override.parameters()[p].parameter;
        for(std::size_t i=0;i<before.size();++i){const double delta=double(a.data()[i])-before.data()[i],changed_delta=double(b.data()[i])-before.data()[i];largest_delta=std::max(largest_delta,std::abs(delta));largest_scaling_error=std::max(largest_scaling_error,std::abs(changed_delta-ratio*delta));}
    }
    check(largest_delta>1e-5&&largest_scaling_error<2e-6,"CLI LR does not scale actual weight updates");
    const auto original_state=load_training_state(directory/"base.bin.data"),kept_state=load_training_state(directory/"keep.bin.data"),changed_state=load_training_state(directory/"override.bin.data"),next_state=load_training_state(directory/"inherited.bin.data");
    const auto& initial_data=original_state.data;
    for(const auto* state:{&kept_state,&changed_state,&next_state}){
        check(state->epoch==original_state.epoch&&state->corpus_path==original_state.corpus_path&&state->tokenizer_path==original_state.tokenizer_path,"CLI changed dataset/epoch");
        check(state->data.training_order==initial_data.training_order&&state->data.validation_order==initial_data.validation_order&&state->data.generator_state==initial_data.generator_state,"CLI reset data sampling state");
    }
    check(kept_state.data.training_cursor==initial_data.training_cursor+2&&changed_state.data.training_cursor==initial_data.training_cursor+2&&next_state.data.training_cursor==initial_data.training_cursor+4,"CLI did not preserve next-batch cursor");
    check(kept_state.processed_tokens==original_state.processed_tokens+16&&changed_state.processed_tokens==kept_state.processed_tokens&&next_state.processed_tokens==changed_state.processed_tokens+16,"CLI token counters inconsistent");
    for(const auto& name:{"base","keep","override","inherited"}){
        const auto state=load_training_state(directory/(std::string(name)+".bin.data"));
        check(state.configuration.at("model_fingerprint")==file_fingerprint(directory/(std::string(name)+".bin")),"model checksum not saved");
        check(state.configuration.at("optimizer_fingerprint")==file_fingerprint(directory/(std::string(name)+"_adamw.bin")),"effective optimizer checksum not saved");
    }
    std::cout<<"PASS: real CLI rates 0.0007/0.0002, all weight updates scale by LR, moments retained, steps 3->4->5, data state retained, persistence verified. Max scaling error="<<largest_scaling_error<<'\n';
}
}
int main(int argc,char** argv){try{if(argc==3&&std::string_view(argv[1])=="--verify-cli")cli_test(argv[2]);else{check(argc==1,"unexpected test arguments");unit_test();}}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}}
