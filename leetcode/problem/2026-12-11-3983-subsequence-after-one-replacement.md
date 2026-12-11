---
layout: leetcode-entry
title: "3983. Subsequence After One Replacement"
permalink: "/leetcode/problem/2026-12-11-3983-subsequence-after-one-replacement/"
leetcode_ui: true
entry_slug: "2026-12-11-3983-subsequence-after-one-replacement"
---

[3983. Subsequence After One Replacement](https://leetcode.com/problems/subsequence-after-one-replacement/solutions/8643072/kotlin-rust-by-samoylenkodmitry-voo0/) medium
[substack](https://dmitriisamoilenko.substack.com/p/11122026-3983-subsequence-after-one?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/dTKo1gEC_DU)

https://dmitrysamoylenko.com/leetcode/

![11.12.2026.webp](/assets/leetcode_daily_images/11.12.2026.webp)
#### Join me on Telegram

#### Problem TLDR

Can match subsequence after at most 1 change

#### Intuition

Precompute suffix counts of matching characters in a backwards pass. Forward pass until unmatched character position matches the leftover suffix counts.

#### Approach

* the single pass solution: pointer 'a' for *truth* match, pointer 'b' for opportunistic jump ahead of 'a' at most 1 position; use max() if truth wins back

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun canMakeSubsequence(s: String, t: String) = t.fold(0 to 0) { (a, b), c ->
        val inc = { i: Int -> i + if (s.getOrNull(i) == c) 1 else 0 }
        inc(a) to max(inc(b), a + 1)
    }.second >= s.length
```
```rust
    pub fn can_make_subsequence(s: String, t: String) -> bool {
        let(mut a,mut b,s)=(0,0,s.as_bytes());
        for c in t.as_bytes(){if b==a||s.get(b)==Some(c){b+=1}if s.get(a)==Some(c){a+=1}}b>=s.len()
    }
```

