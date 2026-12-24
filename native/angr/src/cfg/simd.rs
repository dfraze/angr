//! Vector operations shared by the CFG scanner and its lifting workers.
//! Bit zero always corresponds to the first byte in memory.

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
fn scalar_mask(bytes: &[u8; 16], value: u8) -> u16 {
    bytes
        .iter()
        .enumerate()
        .fold(0, |mask, (i, &b)| mask | (u16::from(b == value) << i))
}

/// Keep the comparison inline so a projection can pass its flags directly.
#[inline]
pub(crate) fn equal_mask(bytes: &[u8; 16], value: u8) -> u16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: the target has SSE2 and the entire unaligned load
        // lies inside the array. Equality ignores signedness.
        unsafe {
            let lanes = _mm_loadu_si128(bytes.as_ptr().cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(lanes, _mm_set1_epi8(value as i8))) as u16
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    scalar_mask(bytes, value)
}

/// Count the leading run in complete 16-byte chunks. The first zero
/// comparison bit is the first mismatch, including for high bytes.
#[inline]
pub(crate) fn matching_prefix(bytes: &[u8], value: u8) -> usize {
    let (chunks, tail) = bytes.as_chunks::<16>();
    for (i, chunk) in chunks.iter().enumerate() {
        let diff = !equal_mask(chunk, value);
        if diff != 0 {
            return 16 * i + diff.trailing_zeros() as usize;
        }
    }
    16 * chunks.len() + tail.iter().take_while(|&&x| x == value).count()
}

#[test]
fn repeated_prefix_stops_at_the_first_different_byte() {
    for fill in [0, 0x7f, 0x90, 0xcc, 0xff] {
        let mut bytes = [fill; 137];
        for n in 0..bytes.len() {
            assert_eq!(matching_prefix(&bytes[..n], fill), n);
            for end in 0..n {
                bytes[end] ^= 1;
                assert_eq!(matching_prefix(&bytes[..n], fill), end);
                bytes[end] ^= 1;
            }
        }
    }
}

pub(crate) mod gaps {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    fn baseline(bytes: &[u8; 64]) -> u64 {
        let mut mask = 0;
        for (i, block) in bytes.as_chunks::<16>().0.iter().enumerate() {
            mask |= u64::from(super::equal_mask(block, 0)) << (16 * i);
        }
        mask
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn avx2(bytes: &[u8; 64]) -> u64 {
        let mut mask = 0;
        for (i, block) in bytes.as_chunks::<32>().0.iter().enumerate() {
            // SAFETY: the chunk supplies all 32 bytes. No alignment is required.
            let data = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            let zero = _mm256_cmpeq_epi8(data, _mm256_setzero_si256());
            mask |= u64::from(_mm256_movemask_epi8(zero) as u32) << (32 * i);
        }
        mask
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw")]
    fn avx512(bytes: &[u8; 64]) -> u64 {
        // SAFETY: the array supplies all 64 bytes. No alignment is required.
        let data = unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) };
        _mm512_cmpeq_epi8_mask(data, _mm512_setzero_si512())
    }

    /// Select once per dense region. Only the two functions above
    /// need wider instructions than the extension's compilation target.
    pub(crate) fn zero_mask() -> fn(&[u8; 64]) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512bw") {
                // SAFETY: the runtime check includes OS support for ZMM state.
                return |bytes| unsafe { avx512(bytes) };
            }
            if is_x86_feature_detected!("avx2") {
                // SAFETY: the runtime check includes OS support for YMM state.
                return |bytes| unsafe { avx2(bytes) };
            }
        }
        baseline
    }

    #[test]
    fn every_zero_mask_agrees_on_unaligned_data() {
        let mut buffer = [0x80; 65];
        let auto = zero_mask();
        for i in 0..=64 {
            for (j, b) in buffer[1..].iter_mut().enumerate() {
                *b = if j == i || j % 13 == i % 13 { 0 } else { 0xff };
            }
            let bytes: &[u8; 64] = buffer[1..].try_into().unwrap();
            let expected = bytes
                .iter()
                .enumerate()
                .fold(0, |m, (j, &b)| m | (u64::from(b == 0) << j));
            assert_eq!(baseline(bytes), expected);
            assert_eq!(auto(bytes), expected);
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is available.
                    assert_eq!(unsafe { avx2(bytes) }, expected);
                }
                if is_x86_feature_detected!("avx512bw") {
                    // SAFETY: AVX-512BW is available.
                    assert_eq!(unsafe { avx512(bytes) }, expected);
                }
            }
        }
    }
}

#[test]
fn byte_equality_handles_every_flag_pattern_and_high_bytes() {
    for bits in 0..=u16::MAX {
        let lanes = std::array::from_fn(|i| u8::from(bits & (1 << i) != 0));
        assert_eq!(equal_mask(&lanes, 1), bits);
        assert_eq!(scalar_mask(&lanes, 1), bits);
    }
    for value in 0..=255 {
        let lanes = std::array::from_fn(|i| if i % 3 == 0 { value } else { !value });
        assert_eq!(equal_mask(&lanes, value), scalar_mask(&lanes, value));
    }
}

/// Insert a positive 31-bit word into a descending group with one free slot.
/// Zero marks an empty slot. Bit 31 is reserved for the overflow row flag.
#[inline]
pub(crate) fn insert_descending(group: [u32; 4], value: u32) -> [u32; 4] {
    debug_assert!((1..1 << 31).contains(&value));
    debug_assert!(group[0] < 1 << 31 && group[3] == 0);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled and the unaligned load and store each
        // span exactly one four-word array. All words fit in signed lanes.
        unsafe {
            let old = _mm_loadu_si128(group.as_ptr().cast());
            let key = _mm_set1_epi32(value as i32);
            // XOR once to fill the smaller suffix with the key, then
            // apply the preceding lane's delta to shift the suffix down.
            let delta = _mm_and_si128(_mm_cmpgt_epi32(key, old), _mm_xor_si128(old, key));
            let out = _mm_xor_si128(_mm_xor_si128(old, delta), _mm_slli_si128::<4>(delta));
            let mut result = [0u32; 4];
            _mm_storeu_si128(result.as_mut_ptr().cast(), out);
            result
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let [a, b, c, _] = group;
        [
            a.max(value),
            b.max(a.min(value)),
            c.max(b.min(value)),
            c.min(value),
        ]
    }
}

#[test]
fn insert_descending_handles_all_positions_and_equal_values() {
    for group in [
        [0; 4],
        [9, 0, 0, 0],
        [9, 6, 0, 0],
        [9, 6, 3, 0],
        [0x7fff_ffff, 0x4000_0000, 1, 0],
    ] {
        for value in (1..=10).chain([0x3fff_ffff, 0x4000_0000, 0x7fff_fffe, 0x7fff_ffff]) {
            let mut expected = group;
            expected[3] = value;
            expected.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(insert_descending(group, value), expected);
        }
    }
}
