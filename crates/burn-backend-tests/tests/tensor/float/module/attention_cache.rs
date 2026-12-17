use super::*;
use burn_tensor::Distribution;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;
use burn_tensor::module::{AttentionCache, attention, attention_fallback};
use burn_tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn_tensor::s;

/// A query and a cache of `capacity` positions per sequence, each sequence attending its own
/// length of them.
struct CacheCall {
    query: TestTensor<4>,
    key: TestTensor<4>,
    value: TestTensor<4>,
    lengths: Vec<usize>,
}

impl CacheCall {
    const HEAD_DIM: usize = 32;

    fn random(
        heads: usize,
        kv_heads: usize,
        seq_q: usize,
        capacity: usize,
        lengths: &[usize],
    ) -> Self {
        let batch = lengths.len();
        let operand = |heads: usize, seq: usize| {
            TestTensor::<4>::random(
                [batch, heads, seq, Self::HEAD_DIM],
                Distribution::Uniform(-1., 1.),
                &Default::default(),
            )
        };
        Self {
            query: operand(heads, seq_q),
            key: operand(kv_heads, capacity),
            value: operand(kv_heads, capacity),
            lengths: lengths.to_vec(),
        }
    }

    fn lengths(&self) -> TestTensorInt<1> {
        let lengths: Vec<i32> = self.lengths.iter().map(|&len| len as i32).collect();
        let count = lengths.len();
        TestTensorInt::<1>::from_data(TensorData::new(lengths, [count]), &Default::default())
    }

    /// The deepest any sequence attends.
    fn depth(&self) -> usize {
        self.lengths.iter().copied().max().unwrap_or(0)
    }

    fn attend(&self, options: AttentionModuleOptions) -> TestTensor<4> {
        self.attend_masked(None, options)
    }

    fn attend_masked(
        &self,
        mask: Option<TestTensorBool<4>>,
        options: AttentionModuleOptions,
    ) -> TestTensor<4> {
        attention(
            self.query.clone(),
            self.key.clone(),
            self.value.clone(),
            mask,
            None,
            Some(AttentionCache::new(self.lengths(), self.depth())),
            options,
        )
    }

    /// The composed attention of each sequence over its attended keys alone.
    fn expected(&self, options: AttentionModuleOptions) -> TestTensor<4> {
        self.expected_masked(None, options)
    }

    /// [`Self::expected`] with `mask`, over the whole capacity, cut to each sequence's keys.
    fn expected_masked(
        &self,
        mask: Option<TestTensorBool<4>>,
        options: AttentionModuleOptions,
    ) -> TestTensor<4> {
        self.expected_with(mask, None, options)
    }

    /// [`Self::expected_masked`] with `bias` too, over the whole capacity, cut alike.
    fn expected_with(
        &self,
        mask: Option<TestTensorBool<4>>,
        bias: Option<TestTensor<4>>,
        options: AttentionModuleOptions,
    ) -> TestTensor<4> {
        let sequences = self
            .lengths
            .iter()
            .enumerate()
            .map(|(b, &len)| {
                attention_fallback(
                    self.query.clone().slice(s![b..b + 1]),
                    self.key.clone().slice(s![b..b + 1, .., 0..len]),
                    self.value.clone().slice(s![b..b + 1, .., 0..len]),
                    mask.clone()
                        .map(|mask| mask.slice(s![b..b + 1, .., .., 0..len])),
                    bias.clone()
                        .map(|bias| bias.slice(s![b..b + 1, .., .., 0..len])),
                    options,
                )
            })
            .collect();
        TestTensor::cat(sequences, 0)
    }

    /// The cache as pools of `page_size`-position pages, stored in reverse order so a page's
    /// index is never its position, and the table naming each sequence's pages.
    fn paged(&self, page_size: usize) -> (TestTensor<4>, TestTensor<4>, TestTensorInt<2>) {
        let [batch, kv_heads, capacity, dim] = self.key.dims();
        let per_sequence = capacity / page_size;
        let num_pages = batch * per_sequence;
        let reversed =
            TestTensorInt::<1>::arange(0..num_pages as i64, &Default::default()).flip([0]);
        let pool = |cache: &TestTensor<4>| {
            cache
                .clone()
                .reshape([batch, kv_heads, per_sequence, page_size, dim])
                .permute([0, 2, 1, 3, 4])
                .reshape([num_pages, kv_heads, page_size, dim])
                .select(0, reversed.clone())
        };
        let (key, value) = (pool(&self.key), pool(&self.value));
        (key, value, reversed.reshape([batch, per_sequence]))
    }

    fn assert_matches(output: TestTensor<4>, expected: TestTensor<4>) {
        output.into_data().assert_approx_eq::<FloatElem>(
            &expected.into_data(),
            Tolerance::rel_abs(1e-2, 1e-3).set_half_precision_relative(1e-1),
        );
    }
}

#[test]
fn test_attention_cache_prompt_chunk_per_sequence_lengths() {
    // A causal chunk of 4 queries over a grouped cache of 32, the sequences 9 and 23 long: each
    // query sees its own sequence's keys up to its own position, none past the length.
    let call = CacheCall::random(4, 2, 4, 32, &[9, 23]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };

    CacheCall::assert_matches(call.attend(options), call.expected(options));
}

#[test]
fn test_attention_cache_windowed_decode_twice() {
    // One query per sequence, a window of 5: a second call reads the same arrival counters as the
    // first, which it only can if the first left them at zero.
    let call = CacheCall::random(4, 1, 1, 64, &[17, 40, 3]);
    let options = AttentionModuleOptions {
        sliding_window: Some(5),
        ..Default::default()
    };
    let expected = call.expected(options);

    CacheCall::assert_matches(call.attend(options), expected.clone());
    CacheCall::assert_matches(call.attend(options), expected);
}

#[test]
fn test_attention_cache_paged_matches_contiguous() {
    let call = CacheCall::random(2, 2, 3, 64, &[20, 64]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };
    let (key, value, pages) = call.paged(16);

    let paged = attention(
        call.query.clone(),
        key,
        value,
        None,
        None,
        Some(AttentionCache::paged(call.lengths(), pages, call.depth())),
        options,
    );

    CacheCall::assert_matches(paged, call.attend(options));
}

#[test]
#[should_panic(expected = "the last positions it attends")]
fn test_attention_cache_refuses_top_left() {
    let call = CacheCall::random(1, 1, 2, 8, &[4]);
    call.attend(AttentionModuleOptions {
        is_causal: true,
        causal_alignment: CausalAlignment::TopLeft,
        ..Default::default()
    });
}

#[test]
fn test_attention_cache_with_mask() {
    // A mask over the whole capacity, hiding every third key, with the lengths hiding what is
    // past each sequence's: a key is seen only where neither hides it.
    let call = CacheCall::random(2, 2, 3, 16, &[11, 7]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };
    let hidden: Vec<bool> = (0..16).map(|key| key % 3 == 1).collect();
    let mask =
        TestTensorBool::<4>::from_data(TensorData::new(hidden, [1, 1, 1, 16]), &Default::default())
            .expand([2, 2, 3, 16]);

    CacheCall::assert_matches(
        call.attend_masked(Some(mask.clone()), options),
        call.expected_masked(Some(mask), options),
    );
}

/// `call`'s cache with each sequence's own keys and values, the last `appended` of its length,
/// passed apart from it: the cache holds noise at their positions, which no attention may read.
fn attend_appended(
    call: &CacheCall,
    appended: usize,
    options: AttentionModuleOptions,
) -> TestTensor<4> {
    attend_appended_with(call, appended, None, None, None, options)
}

/// [`attend_appended`] with a `mask` and a `bias` over the cache's capacity, and the cache in
/// pages of `page_size` positions when one is given.
fn attend_appended_with(
    call: &CacheCall,
    appended: usize,
    mask: Option<TestTensorBool<4>>,
    bias: Option<TestTensor<4>>,
    page_size: Option<usize>,
    options: AttentionModuleOptions,
) -> TestTensor<4> {
    let [batch, kv_heads, capacity, dim] = call.key.dims();
    let own = |cache: &TestTensor<4>| {
        let rows = call
            .lengths
            .iter()
            .enumerate()
            .map(|(b, &len)| cache.clone().slice(s![b..b + 1, .., len - appended..len]))
            .collect();
        TestTensor::cat(rows, 0)
    };
    let (key, value) = (own(&call.key), own(&call.value));
    let cached: Vec<i32> = call
        .lengths
        .iter()
        .map(|&len| (len - appended) as i32)
        .collect();
    let cached =
        TestTensorInt::<1>::from_data(TensorData::new(cached, [batch]), &Default::default());
    // The cache past each sequence's cached positions holds what no attention may read.
    let unread = |cache: &TestTensor<4>| {
        let positions = TestTensorInt::<1>::arange(0..capacity as i64, &Default::default())
            .reshape([1, 1, capacity, 1])
            .expand([batch, kv_heads, capacity, dim]);
        let past = positions.greater_equal(
            cached
                .clone()
                .reshape([batch, 1, 1, 1])
                .expand([batch, kv_heads, capacity, dim]),
        );
        cache.clone().mask_fill(past, 1e3)
    };
    let held = CacheCall {
        query: call.query.clone(),
        key: unread(&call.key),
        value: unread(&call.value),
        lengths: call.lengths.clone(),
    };
    let depth = held.depth() - appended;
    let (cache_key, cache_value, cache) = match page_size {
        Some(page_size) => {
            let (key, value, pages) = held.paged(page_size);
            (key, value, AttentionCache::paged(cached, pages, depth))
        }
        None => (held.key, held.value, AttentionCache::new(cached, depth)),
    };
    attention(
        call.query.clone(),
        cache_key,
        cache_value,
        mask,
        bias,
        Some(cache.with_appended(key, value)),
        options,
    )
}

#[test]
fn test_attention_cache_decode_with_appended_keys() {
    // One query per sequence of four heads to a key head, its own key and value appended past
    // the cache: it sees every cached position and its own, as if the cache held it.
    let call = CacheCall::random(8, 2, 1, 64, &[1, 30, 64]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };

    CacheCall::assert_matches(attend_appended(&call, 1, options), call.expected(options));
}

#[test]
fn test_attention_cache_prompt_chunk_with_appended_keys() {
    // A causal chunk of three queries, their keys and values appended: each sees the cache and
    // the appended keys up to its own position.
    let call = CacheCall::random(4, 2, 3, 32, &[9, 23]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };

    CacheCall::assert_matches(attend_appended(&call, 3, options), call.expected(options));
}

#[test]
fn test_attention_cache_decode_with_appended_keys_not_causal() {
    // Without the causal flag the queries see every appended key.
    let call = CacheCall::random(4, 4, 2, 16, &[5, 12]);
    let options = AttentionModuleOptions::default();

    CacheCall::assert_matches(attend_appended(&call, 2, options), call.expected(options));
}

#[test]
fn test_attention_cache_with_appended_keys_and_mask() {
    // A mask over the capacity hides cached keys 1 and 4, and every position from 9 on, past
    // what either sequence caches: it neither hides an appended key nor shows a hidden one.
    let call = CacheCall::random(4, 2, 2, 16, &[11, 9]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };
    let mask = |past: usize| {
        let hidden: Vec<bool> = (0..16)
            .map(|key| (key < 7 && key % 3 == 1) || key >= past)
            .collect();
        TestTensorBool::<4>::from_data(TensorData::new(hidden, [1, 1, 1, 16]), &Default::default())
            .expand([2, 4, 2, 16])
    };

    CacheCall::assert_matches(
        attend_appended_with(&call, 2, Some(mask(9)), None, None, options),
        call.expected_masked(Some(mask(16)), options),
    );
}

#[test]
fn test_attention_cache_with_appended_keys_and_bias() {
    // A bias over the capacity: the cached keys take it, the appended keys none, whatever it
    // holds at the positions past each sequence's cached ones.
    let call = CacheCall::random(4, 2, 2, 16, &[11, 9]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };
    let bias = TestTensor::<4>::random(
        [2, 4, 2, 16],
        Distribution::Uniform(-2., 2.),
        &Default::default(),
    );
    let cached =
        TestTensorInt::<1>::from_data(TensorData::new(vec![9, 7], [2]), &Default::default());
    let past = TestTensorInt::<1>::arange(0..16, &Default::default())
        .reshape([1, 1, 1, 16])
        .expand([2, 4, 2, 16])
        .greater_equal(cached.reshape([2, 1, 1, 1]).expand([2, 4, 2, 16]));
    let cached_bias = bias.clone().mask_fill(past, 0.);

    CacheCall::assert_matches(
        attend_appended_with(&call, 2, None, Some(bias), None, options),
        call.expected_with(None, Some(cached_bias), options),
    );
}

#[test]
fn test_attention_cache_with_appended_keys_in_a_window() {
    // A window of 4 ending at each query's own position reaches back into the cache.
    let call = CacheCall::random(4, 2, 3, 32, &[9, 23]);
    let options = AttentionModuleOptions {
        is_causal: true,
        sliding_window: Some(4),
        ..Default::default()
    };

    CacheCall::assert_matches(attend_appended(&call, 3, options), call.expected(options));
}

#[test]
fn test_attention_cache_paged_with_appended_keys() {
    let call = CacheCall::random(4, 2, 1, 32, &[9, 23]);
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };

    CacheCall::assert_matches(
        attend_appended_with(&call, 1, None, None, Some(8), options),
        call.expected(options),
    );
}

#[test]
#[should_panic(expected = "appended keys and values hold one position per query")]
fn test_attention_cache_refuses_appended_keys_of_another_length() {
    // Two queries, but one appended position.
    let call = CacheCall::random(1, 1, 2, 8, &[4]);
    let own = |cache: &TestTensor<4>| cache.clone().slice(s![.., .., 3..4]);
    attention(
        call.query.clone(),
        call.key.clone(),
        call.value.clone(),
        None,
        None,
        Some(
            AttentionCache::new(call.lengths(), 3).with_appended(own(&call.key), own(&call.value)),
        ),
        AttentionModuleOptions::default(),
    );
}
