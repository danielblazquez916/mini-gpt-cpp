#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/validation.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

using namespace mini_gpt;
namespace {
void check(bool value,const char* reason){if(!value)throw std::runtime_error(reason);}
template<class F>void rejects(F function){bool rejected=false;try{function();}catch(const std::exception&){rejected=true;}check(rejected,"Expected rejection");}
std::string node(const std::string& id,const std::string& parent,const std::string& role,
    const std::string& lang,const std::string& children="",bool deleted=false) {
    return "{\"message_id\":\""+id+"\",\"parent_id\":"+(parent.empty()?"null":"\""+parent+"\"")+
        ",\"role\":\""+role+"\",\"lang\":\""+lang+"\",\"text\":\"Texto "+id+"\",\"deleted\":"+(deleted?"true":"false")+",\"replies\":["+children+"]}";
}
std::string tree(const std::string& id,const std::string& root){return "{\"message_tree_id\":\""+id+"\",\"prompt\":"+root+"}";}
std::vector<Conversation> read(const std::filesystem::path& file,const std::string& text,DatasetReadStats* stats=nullptr) {
    check(!std::filesystem::exists(file),"Test output already exists");{std::ofstream out(file);out<<text<<'\n';}
    DatasetReadOptions options;options.dataset_schema="oasst2";options.language="es";
    std::vector<Conversation> result;auto counts=read_conversations(file,options,[&](Conversation&& c){result.push_back(std::move(c));});if(stats)*stats=counts;return result;
}
void tests(){
    auto dir=std::filesystem::current_path()/("oasst2_unit_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));check(std::filesystem::create_directory(dir),"Test directory exists");
    const auto a2=node("a2","u2","assistant","es");const auto u2=node("u2","a1","prompter","es",a2);
    const auto a1=node("a1","u1","assistant","es",u2);const auto a3=node("a3","u1","assistant","es");
    const auto root=node("u1","","prompter","es",a1+","+a3);
    auto paths=read(dir/"branches.jsonl",tree("t1",root));check(paths.size()==2,"Did not reconstruct two branches");
    check(paths[0].message_ids==std::vector<std::string>({"u1","a1","u2","a2"}) && paths[1].message_ids==std::vector<std::string>({"u1","a3"}),"Branch order/ancestry mixed");
    check(paths[0].group_id=="t1" && paths[1].group_id=="t1","Tree identity lost");
    const auto es_descendant=node("a_es","u_en","assistant","es");const auto foreign=node("u_en","a_es1","prompter","en",es_descendant);
    DatasetReadStats counts;paths=read(dir/"language.jsonl",tree("language",node("u_es","","prompter","es",node("a_es1","u_es","assistant","es",foreign))),&counts);
    check(paths.size()==1 && paths[0].message_ids==std::vector<std::string>({"u_es","a_es1"}) && counts.language_pruned==1,"Language filter joined across foreign node");
    paths=read(dir/"foreign_root.jsonl",tree("foreign",node("en","","prompter","en",node("es","en","assistant","es"))));check(paths.empty(),"Foreign root was artificially re-rooted");
    paths=read(dir/"deleted.jsonl",tree("deleted",node("u","","prompter","es",node("a","u","assistant","es","",true))));check(paths.empty(),"Deleted response used");
    paths=read(dir/"dangling.jsonl",tree("dangling",node("u","","prompter","es")));check(paths.empty(),"Incomplete conversation used");
    rejects([&]{read(dir/"parent.jsonl",tree("bad",node("u","","prompter","es",node("a","WRONG","assistant","es"))));});
    rejects([&]{read(dir/"duplicate.jsonl",tree("bad",node("u","","prompter","es",node("a","u","assistant","es")+","+node("a","u","assistant","es"))));});
    rejects([&]{read(dir/"roles.jsonl",tree("bad",node("u","","prompter","es",node("u2","u","prompter","es"))));});
    const auto corpus=dir/"many.jsonl";{std::ofstream out(corpus);for(int i=0;i<30;++i){const auto id=std::to_string(i);out<<tree("tree"+id,node("u"+id,"","prompter","es",node("a"+id,"u"+id,"assistant","es")+","+node("b"+id,"u"+id,"assistant","es")))<<'\n';}}
    ConversationDatasetOptions options;options.corpus=corpus;options.reader.dataset_schema="oasst2";options.reader.language="es";options.validation_ratio=.2;options.test_ratio=.1;
    auto first=load_conversation_dataset(options),second=load_conversation_dataset(options);check(first.training.size()==42 && first.validation.size()==12 && first.test.size()==6,"Splits not allocated by whole tree");
    std::map<std::string,DatasetSplit> owners;std::set<std::string> validation;
    for(const auto* split:{&first.training,&first.validation,&first.test})for(const auto& c:*split){auto [it,inserted]=owners.emplace(c.group_id,c.split);check(inserted || it->second==c.split,"Tree leaked across splits");if(c.split==DatasetSplit::validation)validation.insert(c.id);}
    for(const auto& c:second.validation)check(validation.contains(c.id),"Tree split not deterministic");
    options.split_seed=9;auto changed=load_conversation_dataset(options);bool differs=false;for(const auto& c:changed.validation)differs|=!validation.contains(c.id);check(differs,"Split seed has no effect");
    const BPETokenizer tokenizer(260);auto encoded=encode_conversation(tokenizer,first.training.front(),true);bool assistant=false;std::size_t assistants=0,users=0,ends=0;
    for(std::size_t i=0;i<encoded.ids.size();++i){auto id=encoded.ids[i];if(id==BPETokenizer::user_id){assistant=false;check(!encoded.supervision[i],"User marker supervised");++users;}
        else if(id==BPETokenizer::assistant_id){assistant=true;check(!encoded.supervision[i],"Assistant prefix should be provided as context");++assistants;}
        else if(id==BPETokenizer::eot_id){check(encoded.supervision[i]==static_cast<std::uint8_t>(assistant),"EOT mask incorrect");assistant=false;}
        else if(id==BPETokenizer::end_id){check(encoded.supervision[i],"Final END not supervised");++ends;}
        else if(assistant)check(encoded.supervision[i],"Assistant body not fully supervised");else check(!encoded.supervision[i],"User/context body supervised");}
    check(assistants==1 && users==1 && ends==1,"Conversation controls incorrect");
    TextDataLoader loader(encode_conversations(tokenizer,first.training,true),encode_conversations(tokenizer,first.validation,true),256,2,42);
    auto docs=validation_documents(first);auto catalog=make_validation_catalog(loader,docs,first.fingerprint,"bpe",conversation_template);check(!catalog.documents.empty(),"Validation catalogue empty");
    docs.heldout[0].group_id=first.training[0].group_id;rejects([&]{make_validation_catalog(loader,docs,first.fingerprint,"bpe",conversation_template);});
    std::cout<<"PASS: parent/branch identity, maximal paths, strict language pruning, invalid/deleted/incomplete nodes, whole-tree splits, masks and validation isolation\n"<<std::flush;
}
}
int main(int argc,char** argv){try{if(argc==3 && std::string_view(argv[1])=="--inspect-real"){
    ConversationDatasetOptions options;options.corpus=argv[2];options.reader.dataset_schema="oasst2";options.reader.language="es";auto dataset=load_conversation_dataset(options);print_dataset_stats(std::cout,dataset);std::cout<<"fingerprint="<<dataset.fingerprint<<'\n'<<std::flush;
}else{check(argc==1,"Unexpected arguments");tests();}}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}}
