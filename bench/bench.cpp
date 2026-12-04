#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <cstdlib>
#include <stdint.h>

#include "cmd_line_parser/parser.hpp"
#include "essentials/essentials.hpp"
#include "tinyformat/tinyformat.h"

// madras_sorcery_core's vint.hpp is self-contained (only needs compat.hpp)
// and is already on every target's include path via bench/CMakeLists.txt's
// directory-scoped include_directories(${MADRAS_SOURCE_DIR}/include), so
// it's safe to pull in unconditionally here for the svint60 encoder, not
// just in the USE_MADRAS translation unit.
#include "madras/dv1/ds_common/vint.hpp"

static constexpr int SEARCH_RUNS = 10;
static constexpr uint64_t NOT_FOUND = UINT64_MAX;
static const char* TMP_INDEX_FILENAME = "tmp.bin";

std::vector<std::string> load_strings(const std::string& filepath, bool to_unique) {
    std::ifstream ifs(filepath);
    if (!ifs) {
        tfm::errorfln("Failed to open %s", filepath);
        exit(1);
    }
    std::vector<std::string> strings;
    for (std::string line; std::getline(ifs, line);) {
        strings.push_back(line);
    }
    if (to_unique) {
        std::sort(strings.begin(), strings.end());
        strings.erase(std::unique(strings.begin(), strings.end()), strings.end());
    }
    return strings;
}
std::vector<std::string> sample_strings(const std::vector<std::string>& strings, std::uint64_t num_samples,
                                        std::uint64_t random_seed) {
    std::mt19937_64 engine(random_seed);
    std::uniform_int_distribution<std::uint64_t> dist(0, strings.size() - 1);

    std::vector<std::string> sampled(num_samples);
    for (std::uint64_t i = 0; i < num_samples; i++) {
        sampled[i] = strings[dist(engine)];
    }
    return sampled;
}

typedef struct {
    bool force_asc;
    bool as_int;
    int trie_count;
    bool split_tails;
    std::string other_opts;
} build_opts;

// Which byte encoding encode_int() below uses for -i/assume_int mode.
// Set once from the -v/--svint-encoding CLI flag at the top of main();
// a global (rather than threading a parameter through every build()/
// lookup() template across every engine, several of which don't have
// build_opts in scope, e.g. lookup()'s signature) keeps this a minimal,
// consistent change across all engines that call encode_int().
static bool g_use_svint_encoding = false;

#if defined(_MSC_VER)
    #include <intrin.h>
    #define bswap64(x) _byteswap_uint64(x)
#else
    #define bswap64(x) __builtin_bswap64(x)
#endif

static inline void encode_int64_sortable(int64_t value, uint8_t *out) {
  uint64_t u;
  memcpy(&u, &value, sizeof(u));
  u ^= 0x8000000000000000ULL;
  u = bswap64(u);
  memcpy(out, &u, sizeof(u));
}

static inline int64_t decode_int64_sortable(const uint8_t *in) {
  uint64_t u;
  memcpy(&u, in, sizeof(u));
  u = bswap64(u);
  u ^= 0x8000000000000000ULL;
  int64_t value;
  memcpy(&value, &u, sizeof(value));
  return value;
}

// NOTE: svint60 is variable-length (1-8 bytes) and NOT byte-comparable
// across different lengths the way the fixed 8-byte sortable encoding is
// -- lexicographic order of svint60-encoded keys doesn't match numeric
// order once magnitudes cross a length boundary. Fine for this bench's
// point-lookup/build/memory measurements (any consistent byte encoding
// supports exact lookup), just not for anything relying on ascending
// numeric iteration order.
static inline void encode_int(int64_t value, uint8_t *out, size_t &isize) {
    if (g_use_svint_encoding) {
        isize = gen::get_svint60_len(value);
        gen::copy_svint60(value, out, isize);
    } else {
        encode_int64_sortable(value, out);
        isize = 8;
    }
}

template <class T>
std::unique_ptr<T> build(std::vector<std::string>&, build_opts& opts);
template <class T>
uint64_t lookup(T*, const std::string&, bool as_str_or_int);
template <class T>
uint64_t decode(T*, uint64_t);
template <class T>
uint64_t get_memory(T*);

#ifdef USE_FST
#include <fst.hpp>
using trie_t = fst::Trie;
static const uint32_t SPARSE_DENSE_RATIO = 16;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>(keys, true, SPARSE_DENSE_RATIO);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    auto res = trie->exactSearch(query);
    return res != fst::kNotFound ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
template <>
uint64_t get_memory(trie_t* trie) {
    std::ofstream ofs(TMP_INDEX_FILENAME);
    trie->save(ofs);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_DARTS
#include "darts/darts.h"
using trie_t = Darts::DoubleArray;
#endif
#ifdef USE_DARTSC
#include "darts-clone/darts.h"
using trie_t = Darts::DoubleArrayImpl<void, void, int32_t, void>;
#endif
#if defined(USE_DARTS) || defined(USE_DARTSC)
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& key_strs, build_opts& opts) {
    std::size_t num_keys = key_strs.size();
    std::vector<const char*> keys(num_keys);
    for (std::size_t i = 0; i < num_keys; ++i) {
        keys[i] = key_strs[i].c_str();
    }

    auto trie = std::make_unique<trie_t>();
    trie->build(num_keys, keys.data());
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    auto res = trie->exactMatchSearch<int32_t>(query.c_str(), query.length());
    return res != -1 ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
template <>
uint64_t get_memory(trie_t* trie) {
    trie->save(TMP_INDEX_FILENAME);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_CEDAR
#include "cedar/cedar.h"
#endif
#ifdef USE_CEDARPP
#include "cedar/cedarpp.h"
#endif
#if defined(USE_CEDAR) || defined(USE_CEDARPP)
using trie_t = cedar::da<uint32_t>;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>();
    if (!opts.as_int) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            trie->update(keys[i].c_str(), keys[i].size(), uint32_t(i));
        }
        return trie;
    }
    int64_t ival;
    uint8_t istr[16];
    size_t isize;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        ival = atoll(keys[i].c_str());
        encode_int(ival, istr, isize);
        trie->update((const char *) istr, isize, uint32_t(i));
    }
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    if (as_str_or_int) {
        auto res = trie->exactMatchSearch<uint32_t>(query.c_str(), query.length());
        return res != uint32_t(trie_t::error_code::CEDAR_NO_VALUE) ? uint64_t(res) : NOT_FOUND;
    }
    uint8_t istr[16];
    size_t isize;
    int64_t ival = atoll(query.c_str());
    encode_int(ival, istr, isize);
    auto res = trie->exactMatchSearch<uint32_t>((const char *) istr, isize);
    return res != uint32_t(trie_t::error_code::CEDAR_NO_VALUE) ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
template <>
uint64_t get_memory(trie_t* trie) {
    trie->save(TMP_INDEX_FILENAME);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_DASTRIE
#include "dastrie/dastrie.h"
using trie_t = dastrie::trie<uint32_t>;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    using builder_t = dastrie::builder<const char*, uint32_t>;
    using record_t = builder_t::record_type;

    std::vector<record_t> records(keys.size());
    for (uint32_t i = 0; i < keys.size(); ++i) {
        records[i] = record_t{keys[i].c_str(), i};
    }

    builder_t builder;
    builder.build(records.data(), records.data() + records.size());

    {
        std::ofstream ofs(TMP_INDEX_FILENAME, std::ios::binary);
        builder.write(ofs);
    }

    std::ifstream ifs(TMP_INDEX_FILENAME, std::ios::binary);
    auto trie = std::make_unique<trie_t>();
    trie->read(ifs);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    auto res = trie->get(query.c_str(), UINT32_MAX);
    return res != UINT32_MAX ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
template <>
uint64_t get_memory(trie_t* trie) {
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_TX
#include <tx.hpp>
using trie_t = tx_tool::tx;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    {
        trie_t trie;
        trie.build(keys, TMP_INDEX_FILENAME);
    }
    auto trie = std::make_unique<trie_t>();
    trie->read(TMP_INDEX_FILENAME);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    static size_t retLen = 0;
    auto res = trie->prefixSearch(query.c_str(), query.length(), retLen);
    return res != tx_tool::tx::NOTFOUND ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    static std::string ret;
    trie->reverseLookup(tx_tool::uint(query), ret);
    return ret.size();
}
template <>
uint64_t get_memory(trie_t*) {
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_MARISA
#include <marisa.h>
using trie_t = marisa::Trie;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    marisa::Keyset keyset;
    if (!opts.as_int) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            keyset.push_back(keys[i].c_str(), keys[i].length(), 1.0F);
        }
    } else {
        int64_t ival;
        char istr[16];
        size_t isize;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            ival = atoll(keys[i].c_str());
            encode_int(ival, (uint8_t *) istr, isize);
            keyset.push_back(istr, isize, 1.0F);
        }
    }
    marisa::NodeOrder param_node_order = MARISA_DEFAULT_ORDER;
    if (opts.force_asc)
        param_node_order = MARISA_LABEL_ORDER;
    auto trie = std::make_unique<trie_t>();
    trie->build(keyset, opts.trie_count | param_node_order);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    static marisa::Agent agent;
    if (as_str_or_int) {
        agent.set_query(query.c_str(), query.length());
        return trie->lookup(agent) ? uint64_t(agent.key().id()) : NOT_FOUND;
    }
    char istr[16];
        size_t isize;
    int64_t ival = atoll(query.c_str());
    encode_int(ival, (uint8_t *) istr, isize);
    agent.set_query(istr, isize);
    return trie->lookup(agent) ? uint64_t(agent.key().id()) : NOT_FOUND;

}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    static marisa::Agent agent;
    agent.set_query(query);
    trie->reverse_lookup(agent);
    return agent.key().length();
}
template <>
uint64_t get_memory(trie_t* trie) {
    trie->save(TMP_INDEX_FILENAME);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_MADRAS
#include <madras/dv1/builder/madras_builder.hpp>
#include <madras/dv1/reader/static_table_map.hpp>
class cleanup_madras : public madras::dv1::cleanup_interface {
    private:
        std::vector<uint8_t> *output_buf;
    public:
        virtual ~cleanup_madras() {
        }
        void release() {
            //delete output_buf;
        }
        void init(std::vector<uint8_t> *_output_buf) {
            output_buf = _output_buf;
        }
};
using trie_t = madras::dv1::static_table_map;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    madras::dv1::bldr_options bldr_opts = madras::dv1::dflt_opts;
    bldr_opts.sort_nodes_on_freq = true;  // nodes in frequency order unless -a
    if (opts.force_asc) {
        bldr_opts.leap_frog = true;
        bldr_opts.sort_nodes_on_freq = false;
    }
    bldr_opts.max_inner_tries = opts.trie_count - 1;
    bldr_opts.max_groups = 1;
    bldr_opts.partial_sfx_coding = false;
    if (opts.split_tails)
        bldr_opts.split_tails_method = 1;
#ifdef USE_MADRAS_BLK
    // madras_blk: block index for the keys. The index is loaded into
    // memory below, so no block cache (blk_cache) is set: blocks are read
    // in place, as madras reads its trie.
    bldr_opts.index_type = MDX_INDEX_MADRAS_BLK;
    // -o e: tails e coded (2 byte tails inline), no inner tries; needs
    // madras_core's blk-e-tails branch
    // if (opts.other_opts == "e")
    //     bldr_opts.blk_tails = MDX_BLK_TAILS_E;
#endif
    madras::dv1::builder trie_bldr(TMP_INDEX_FILENAME, "kv_table,Key", 1, "t", "u", "0",
                0, 1, &bldr_opts);
    if (!opts.as_int) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            trie_bldr.insert((const uint8_t *) keys[i].c_str(), keys[i].length());
        }
    } else {
        int64_t ival;
        uint8_t istr[16];
        size_t isize;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            ival = atoll(keys[i].c_str());
            encode_int(ival, istr, isize);
            trie_bldr.insert((const uint8_t *) istr, isize);
        }
    }
    //std::vector<uint8_t> *output_buf = new std::vector<uint8_t>();
    //trie_bldr.set_out_vec(output_buf);
    trie_bldr.build_and_write_all(true, TMP_INDEX_FILENAME);
    trie_bldr.close_file();
    auto trie = std::make_unique<trie_t>();
    // trie->map_file_to_mem(TMP_INDEX_FILENAME);
    trie->load(TMP_INDEX_FILENAME);
    //trie->load_from_mem(output_buf->data(), output_buf->size());
    cleanup_madras *cleanup_obj = new cleanup_madras();
    cleanup_obj->init(nullptr);
    trie->set_cleanup_object(cleanup_obj);
    return trie;
}
template <>
uint64_t get_memory(trie_t* trie) {
    return essentials::file_size(TMP_INDEX_FILENAME);
    //return trie->get_size();
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    static madras::dv1::input_ctx in_ctx;
    if (as_str_or_int) {
        in_ctx.key = (const uint8_t *) query.c_str();
        in_ctx.key_len = query.length();
        return trie->lookup(in_ctx) ? trie->leaf_rank1(in_ctx.node_id) : NOT_FOUND;
    }
    uint8_t istr[16];
    size_t isize;
    int64_t ival = atoll(query.c_str());
    encode_int(ival, istr, isize);
    in_ctx.key = (const uint8_t *) istr;
    in_ctx.key_len = isize;
    return trie->lookup(in_ctx) ? trie->leaf_rank1(in_ctx.node_id) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    uint8_t out_key[trie->get_max_key_len()];
    uint32_t out_key_len;
    trie->reverse_lookup(query, &out_key_len, out_key);
    return out_key_len;
}
#endif

#ifdef USE_ART
#include <art.hpp>
using trie_t = art::art_trie;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>();
    if (!opts.as_int) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            trie->art_insert((const uint8_t *) keys[i].c_str(), keys[i].length(), trie.get());
        }
        return trie;
    }
    int64_t ival;
    uint8_t istr[16];
    size_t isize;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        ival = atoll(keys[i].c_str());
        encode_int(ival, istr, isize);
        trie->art_insert((const uint8_t *) istr, isize, trie.get());
    }
    return trie;
}
template <>
uint64_t get_memory(trie_t* trie) {
    return trie->art_size_in_bytes();
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    if (as_str_or_int) {
        return (trie->art_search((const uint8_t *) query.c_str(), query.length()) != nullptr ? 1 : NOT_FOUND);
    }
    int64_t ival = atoll(query.c_str());
    uint8_t istr[16];
    size_t isize;
    encode_int(ival, istr, isize);
    return (trie->art_search(istr, isize) != nullptr ? 1 : NOT_FOUND);
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
#endif

#ifdef USE_COCO_TRIE
#include <uncompacted_trie.hpp>
#include <utils.hpp>
#include <CoCo-trie_v2.hpp>
using trie_t = CoCo_v2<>;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    datasetStats ds = dataset_stats_from_vector(keys);
    // Global variables
    MIN_CHAR = ds.get_min_char();
    ALPHABET_SIZE = ds.get_alphabet_size();
    auto trie = std::make_unique<trie_t>(keys);
    return trie;
}
template <>
uint64_t get_memory(trie_t* trie) {
    return trie->size_in_bits()/8;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    return trie->look_up(query.c_str());
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
#endif

#ifdef USE_XCDAT_7
#include <xcdat.hpp>
using trie_t = xcdat::trie_7_type;
#endif
#ifdef USE_XCDAT_8
#include <xcdat.hpp>
using trie_t = xcdat::trie_8_type;
#endif
#ifdef USE_XCDAT_15
#include <xcdat.hpp>
using trie_t = xcdat::trie_15_type;
#endif
#ifdef USE_XCDAT_16
#include <xcdat.hpp>
using trie_t = xcdat::trie_16_type;
#endif

#if defined(USE_XCDAT_7) || defined(USE_XCDAT_8) || defined(USE_XCDAT_15) || defined(USE_XCDAT_16)
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>(keys);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    return trie->lookup(query).value_or(NOT_FOUND);
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    static std::string ret;
    trie->decode(query, ret);
    return ret.size();
}
template <>
uint64_t get_memory(trie_t* trie) {
    xcdat::save(*trie, TMP_INDEX_FILENAME);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_PDT
#include <succinct/mapper.hpp>
#include <tries/compressed_string_pool.hpp>
#include <tries/path_decomposed_trie.hpp>
using trie_t = succinct::tries::path_decomposed_trie<succinct::tries::compressed_string_pool>;
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>(keys);
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    auto res = trie->index(query);
    return res != static_cast<size_t>(-1) ? uint64_t(res) : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return trie->operator[](query).size();
}
template <>
uint64_t get_memory(trie_t* trie) {
    succinct::mapper::freeze(*trie, TMP_INDEX_FILENAME);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

#ifdef USE_HATTRIE
#include <tsl/htrie_map.h>
using trie_t = tsl::htrie_map<char, uint32_t>;
#endif
#ifdef USE_ARRAYHASH
#include <tsl/array_map.h>
using trie_t = tsl::array_map<char, uint32_t>;  // although this is not trie...
#endif

#if defined(USE_HATTRIE) || defined(USE_ARRAYHASH)
class serializer {
  public:
    serializer(const char* file_name) {
        m_ostream.exceptions(m_ostream.badbit | m_ostream.failbit);
        m_ostream.open(file_name);
    }
    template <class T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void operator()(const T& value) {
        m_ostream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }
    void operator()(const char* value, std::size_t value_size) {
        m_ostream.write(value, value_size);
    }

  private:
    std::ofstream m_ostream;
};
template <>
std::unique_ptr<trie_t> build(std::vector<std::string>& keys, build_opts& opts) {
    auto trie = std::make_unique<trie_t>();
    for (std::size_t i = 0; i < keys.size(); ++i) {
        trie->insert(keys[i].c_str(), uint32_t(i));
    }
    return trie;
}
template <>
uint64_t lookup(trie_t* trie, const std::string& query, bool as_str_or_int) {
    auto it = trie->find(query.c_str());
    return it != trie->end() ? *it : NOT_FOUND;
}
template <>
uint64_t decode(trie_t* trie, uint64_t query) {
    return 0;
}
template <>
uint64_t get_memory(trie_t* trie) {
    serializer serial(TMP_INDEX_FILENAME);
    trie->serialize(serial);
    return essentials::file_size(TMP_INDEX_FILENAME);
}
#endif

template <class T>
void main_template(const char* title, std::vector<std::string>& keys, std::vector<std::string>& queries,
                   bool run_decode, build_opts& opts) {
    essentials::json_lines logger;
    logger.add("name", title);

    std::unique_ptr<T> trie;
    {
        essentials::timer<essentials::clock_type, std::chrono::nanoseconds> tm;
        tm.start();
        trie = build<T>(keys, opts);
        tm.stop();
        logger.add("build_ns_per_key", tm.average() / keys.size());
    }

    {
        bool as_str_or_int = !opts.as_int;
        essentials::timer<essentials::clock_type, std::chrono::nanoseconds> tm;
        for (int i = 0; i <= SEARCH_RUNS; ++i) {
            tm.start();
            for (const auto& query : queries) {
                if (lookup(trie.get(), query, as_str_or_int) == NOT_FOUND) {
                    tfm::errorfln("Not found: %s", query);
                    return;
                }
            }
            tm.stop();
        }
        tm.discard_first();  // for warming up
        logger.add("lookup_ns_per_query", tm.average() / queries.size());
        logger.add("best_lookup_ns_per_query", tm.min() / queries.size());
    }

    bool as_str_or_int = !opts.as_int;
    if (run_decode) {
        std::vector<uint64_t> ids(queries.size());
        for (size_t i = 0; i < queries.size(); i++) {
            ids[i] = lookup(trie.get(), queries[i], as_str_or_int);
        }

        essentials::timer<essentials::clock_type, std::chrono::nanoseconds> tm;
        for (int i = 0; i <= SEARCH_RUNS; ++i) {
            tm.start();
            for (const auto id : ids) {
                if (decode(trie.get(), id) == 0) {
                    tfm::errorfln("Not found: %d", id);
                    return;
                }
            }
            tm.stop();
        }
        tm.discard_first();  // for warming up
        logger.add("decode_ns_per_query", tm.average() / ids.size());
        logger.add("best_decode_ns_per_query", tm.min() / ids.size());
    }

    const uint64_t mem = get_memory(trie.get());
    logger.add("memory_in_bytes", mem);

    logger.print();
}

cmd_line_parser::parser make_parser(int argc, char** argv) {
    cmd_line_parser::parser p(argc, argv);
    p.add("input_keys", "Input filepath of keywords");
    p.add("num_samples", "Number of sample keys for searches (default=100000)", "-n", false);
    p.add("random_seed", "Random seed for sampling (default=13)", "-s", false);
    p.add("to_unique", "Unique strings? (default=false)", "-u", false);
    p.add("force_asc", "Force Ascending label order? (default=false)", "-a", false);
    p.add("assume_int", "Assume input is integer? (default=false)", "-i", false);
    p.add("svint_encoding", "In -i mode, encode integers with variable-length svint60 "
          "instead of the fixed 8-byte sortable encoding? (default=false)", "-v", false);
    p.add("trie_count", "Compression level? (default=1)", "-d", false);
    p.add("split_tails", "Split tails (madras)? (default=false)", "-t", false);
    p.add("other_opts", "Other options? (default=empty)", "-o", false);
    return p;
}

int main(int argc, char* argv[]) {
#ifndef NDEBUG
    tfm::warnfln("The code is running in debug mode.");
#endif
    std::ios::sync_with_stdio(false);

    auto p = make_parser(argc, argv);
    if (!p.parse()) {
        return 1;
    }

    const auto input_keys = p.get<std::string>("input_keys");
    const auto num_samples = p.get<std::uint64_t>("num_samples", 100000);
    const auto random_seed = p.get<std::uint64_t>("random_seed", 13);
    const auto to_unique = p.get<bool>("to_unique", false);
    const auto force_asc = p.get<bool>("force_asc", false);
    const auto as_int = p.get<bool>("assume_int", false);
    g_use_svint_encoding = p.get<bool>("svint_encoding", false);
    const auto trie_count = p.get<int>("trie_count", 1);
    const auto split_tails = p.get<bool>("split_tails", false);
    const auto other_opts = p.get<std::string>("other_opts");

    build_opts opts;
    opts.force_asc = force_asc;
    opts.as_int = as_int;
    opts.trie_count = trie_count;
    opts.split_tails = split_tails;
    opts.other_opts = other_opts;

    auto keys = load_strings(input_keys, to_unique);
    auto queries = sample_strings(keys, num_samples, random_seed);

#ifdef USE_FST
    main_template<trie_t>("FST", keys, queries, false, opts);
#endif
#ifdef USE_DARTS
    main_template<trie_t>("DARTS", keys, queries, false, opts);
#endif
#ifdef USE_DARTSC
    main_template<trie_t>("DARTSC", keys, queries, false, opts);
#endif
#ifdef USE_CEDAR
    main_template<trie_t>("CEDAR", keys, queries, false, opts);
#endif
#ifdef USE_CEDARPP
    main_template<trie_t>("CEDARPP", keys, queries, false, opts);
#endif
#ifdef USE_DASTRIE
    main_template<trie_t>("DASTRIE", keys, queries, false, opts);
#endif
#ifdef USE_TX
    main_template<trie_t>("TX", keys, queries, true, opts);
#endif
#ifdef USE_MARISA
    main_template<trie_t>("MARISA", keys, queries, true, opts);
#endif
#ifdef USE_MADRAS
#ifdef USE_MADRAS_BLK
    // with blk-e-tails: other_opts == "e" ? "MADRAS_BLK_E" : "MADRAS_BLK"
    main_template<trie_t>("MADRAS_BLK", keys, queries, true, opts);
#else
    main_template<trie_t>("MADRAS", keys, queries, true, opts);
#endif
#endif
#ifdef USE_ART
    main_template<trie_t>("ART", keys, queries, false, opts);
#endif
#ifdef USE_COCO_TRIE
    main_template<trie_t>("COCO_TRIE", keys, queries, false, opts);
#endif
#ifdef USE_XCDAT_7
    main_template<trie_t>("XCDAT_7", keys, queries, true, opts);
#endif
#ifdef USE_XCDAT_8
    main_template<trie_t>("XCDAT_8", keys, queries, true, opts);
#endif
#ifdef USE_XCDAT_15
    main_template<trie_t>("XCDAT_15", keys, queries, true, opts);
#endif
#ifdef USE_XCDAT_16
    main_template<trie_t>("XCDAT_16", keys, queries, true, opts);
#endif
#ifdef USE_PDT
    main_template<trie_t>("PDT", keys, queries, true, opts);
#endif
#ifdef USE_HATTRIE
    main_template<trie_t>("HATTRIE", keys, queries, false, opts);
#endif
#ifdef USE_ARRAYHASH
    main_template<trie_t>("ARRAYHASH", keys, queries, false, opts);
#endif
    std::remove(TMP_INDEX_FILENAME);

    return 0;
}
