#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/data_loader.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace mini_gpt;
namespace {
void check(bool ok,const char* reason){if(!ok)throw std::runtime_error(reason);}
template<class F>void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"Invalid TSV accepted");}
const std::string header="comment_id\tcomment\tinfluencer\tinfluencer_gender\tmedia\tlabel\r\n";
void write(const std::filesystem::path& path,const std::string& text){std::ofstream file(path,std::ios::binary);file<<text;check(bool(file),"Fixture write");}
void windows(const ArticleDataset& dataset,std::size_t context) {
    BPETokenizer tokenizer(260);std::vector<Article> all=dataset.training;
    all.insert(all.end(),dataset.validation.begin(),dataset.validation.end());all.insert(all.end(),dataset.test.begin(),dataset.test.end());
    all.push_back({"long",std::string(950,'a'),DatasetSplit::training});
    const auto encoded=encode_articles(tokenizer,all);
    TextDataLoader loader(encoded,encoded,context,4,42,false);
    std::size_t index=0,total=0,expected=0;
    for(std::size_t d=0;d<encoded.size();++d) {
        const auto& ids=encoded[d].ids;
        check(ids.front()==BPETokenizer::end_id&&ids.back()==BPETokenizer::end_id,"Document delimiters");
        check(tokenizer.decode(std::span(ids).subspan(1,ids.size()-2))==all[d].text,"UTF-8 byte roundtrip");
        std::vector<std::size_t> visits(ids.size());expected+=ids.size()-1;
        std::size_t next=1;
        while(next<ids.size()) {
            const auto begin=next==1?0:next-1-context/2,end=std::min(ids.size()-1,begin+context);
            const auto w=loader.validation_window(index);
            check(w.document==d&&w.input_start==begin&&w.first_target==next&&w.length==end-begin,"Window boundary mismatch");
            const std::size_t selected[]={index++};const auto batch=loader.validation_batch(selected);
            for(std::size_t p=0;p<context;++p) {
                if(p<end-begin) {
                    check(batch.inputs[p]==ids[begin+p]&&batch.targets[p]==ids[begin+p+1],"Target must be shifted exactly one token");
                    check(bool(batch.mask[p])==(begin+p+1>=next),"Overlap mask mismatch");
                    if(batch.mask[p]){++visits[begin+p+1];++total;}
                }else check(!batch.mask[p],"Padding contributes to loss");
            }
            next=end+1;
        }
        for(std::size_t i=1;i<visits.size();++i)check(visits[i]==1,"Lost or repeated target / article boundary crossed");
    }
    check(total==expected&&index==loader.validation_sample_count(),"Coverage mismatch");
    auto a=loader.next_batch();const auto saved=loader.state();auto b=loader.next_batch();loader.restore_state(saved);auto c=loader.next_batch();
    check(a&&b&&c&&b->inputs==c->inputs&&b->targets==c->targets&&b->mask==c->mask,"Sampler restore mismatch");
    std::cout<<"PASS TSV roundtrip, target shift, all targets once, overlap/padding masks and sampler restore; supervised="<<total<<'\n';
}
void run() {
    const auto dir=std::filesystem::current_path()/("tsv_test_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(std::filesystem::create_directory(dir),"Fixture exists");
    ConversationDatasetOptions o;o.corpus=dir/"train.tsv";o.validation_corpus=dir/"dev.tsv";o.test_corpus=dir/"test.tsv";
    const auto train=header+"a\t\"Español\tcon \"\"comillas\"\"\r\ny salto <|user|>\"\tx\tf\ty\tNOE\r\n"
        "b\tOtra respuesta\tx\tf\ty\tOFP\r\n"
        "c\tGrupo excluido\tx\tf\ty\tOFG\r\n"
        "d\tNormal excluido\tx\tf\ty\tNO\r\n";
    write(o.corpus,"\xef\xbb\xbf"+train);write(o.validation_corpus,header+"v\tValidación\tx\tf\ty\tNOE\n");
    write(o.test_corpus,header+"t\tPrueba\tx\tf\ty\tOFP\n");TsvOptions t;
    auto dataset=load_tsv_dataset(o,t);
    check(dataset.documents.training.size()==2&&dataset.splits[0].filtered==2,"Category whitelist");
    check(dataset.documents.training[0].text=="Español\tcon \"comillas\"\r\ny salto <|user|>","Quoted TSV altered content");
    windows(dataset.documents,8);windows(dataset.documents,256);const auto fingerprint=dataset.documents.fingerprint;
    check(fingerprint==load_tsv_dataset(o,t).documents.fingerprint,"Fingerprint not deterministic");
    write(o.corpus,train+"dup\tOtra   respuesta\tx\tf\ty\tOFP\n");
    check(load_tsv_dataset(o,t).splits[0].within_duplicates==1,"Whitespace duplicate missed");
    write(o.validation_corpus,header+"v\tValidación\tx\tf\ty\tNOE\nv2\tOtra respuesta\tx\tf\ty\tOFP\n");
    rejects([&]{load_tsv_dataset(o,t);});t.duplicates="holdout-first";dataset=load_tsv_dataset(o,t);
    check(dataset.documents.training.size()==1&&dataset.documents.validation.size()==2&&dataset.splits[0].cross_duplicates==2,"Holdout priority failed");
    write(o.test_corpus,header+"t\tPrueba\tx\tf\ty\tOFP\nt2\tOtra respuesta\tx\tf\ty\tOFP\n");
    check(load_tsv_dataset(o,t).splits[1].cross_duplicates==1,"Test must take precedence over dev");
    write(o.test_corpus,header+"t\tPrueba\tx\tf\ty\tOFP\nb\tOtra respuesta\tx\tf\ty\tNO\n");
    dataset=load_tsv_dataset(o,t);
    check(dataset.splits[0].label_disagreements==2&&dataset.splits[1].label_disagreements==1&&dataset.documents.training.size()==1,"Label disagreement / unselected held-out duplicate leaked into training");
    write(o.test_corpus,header+"a\tConflicting ID text\tx\tf\ty\tNOE\n");rejects([&]{load_tsv_dataset(o,t);});
    write(o.test_corpus,header+"t\tPrueba\tx\tf\ty\tOFP\n");write(o.validation_corpus,header+"v\tValidación\tx\tf\ty\tNOE\n");
    for(const auto& bad:std::vector<std::string>{"x\t\tx\tf\ty\tNOE\n","x\tExtra\tx\tf\ty\tNOE\textra\n",std::string("x\t\xff")+"\tx\tf\ty\tNOE\n"}) {
        write(o.corpus,train+bad);o.reader.skip_invalid=false;rejects([&]{load_tsv_dataset(o,t);});o.reader.skip_invalid=true;
        check(load_tsv_dataset(o,t).splits[0].invalid==1,"Invalid semantic row not counted");
    }
    for(const auto& bad:{"x\t\"unclosed","x\tbad\"quote\tx\tf\ty\tNOE\n","x\t\"closed\"bad\tx\tf\ty\tNOE\n"}) {
        write(o.corpus,train+bad);rejects([&]{load_tsv_dataset(o,t);});
    }
    write(o.corpus,train);o.reader.max_record_bytes=12;rejects([&]{load_tsv_dataset(o,t);});o.reader.max_record_bytes=1024;
    t.labels={"Typo"};rejects([&]{load_tsv_dataset(o,t);});t.labels={"NOE","OFP"};
    const cli::Arguments args={"test","--validation-corpus",o.validation_corpus.string(),"--test-corpus",o.test_corpus.string()};
    const auto input=dataset_input(args,o.corpus);check(input.tsv&&!input.conversational,"TSV auto detection");
    auto restored=cli::Arguments{"test"};restore_configuration_arguments(restored,dataset_configuration(input));
    check(dataset_configuration(dataset_input(restored,o.corpus))==dataset_configuration(input),"TSV resume configuration");
    for(const auto& extra:std::vector<cli::Arguments>{{"--assistant-only"},{"--validation-ratio","0.2"},{"--tsv-labels","NOE,"},{"--tsv-duplicates","ignore"}}) {
        auto bad=args;bad.insert(bad.end(),extra.begin(),extra.end());rejects([&]{dataset_input(bad,o.corpus);});
    }
    std::cout<<"PASS TSV parser/BOM/UTF-8/quotes/tabs/newlines, malformed rows, limits, official splits, duplicates, filters, CLI resume\n";
}
}
int main(){try{run();}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
