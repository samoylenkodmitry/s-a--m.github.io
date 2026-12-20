---
layout: leetcode-entry
title: "2104. Sum of Subarray Ranges"
permalink: "/leetcode/problem/2026-12-20-2104-sum-of-subarray-ranges/"
leetcode_ui: true
entry_slug: "2026-12-20-2104-sum-of-subarray-ranges"
---

[2104. Sum of Subarray Ranges](https://leetcode.com/problems/sum-of-subarray-ranges/solutions/8654883/kotlin-rust-by-samoylenkodmitry-y7u2/) medium
[substack](https://dmitriisamoilenko.substack.com/p/20122026-2104-sum-of-subarray-ranges?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/QRvMcsiHgXg)

https://dmitrysamoylenko.com/leetcode/

![20.12.2026.webp](/assets/leetcode_daily_images/20.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1578

#### Problem TLDR

Sum all subarrays max-min

#### Intuition

Brute-force

#### Approach

* careful with the inner pointer: it should include the same end for all the subarrays

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun subArrayRanges(n: IntArray) = setOf(1L, -1L).sumOf { s ->
        n.indices.sumOf{n.drop(it).map{s*it}.scan(s*n[it],::max).sum()}
    }
```
```rust
    pub fn sub_array_ranges(n: Vec<i32>) -> i64 {
        let mut r=0;for s in[-1,1]{for i in 0..n.len(){let mut m=s*n[i];
        for x in &n[i..] { m = m.max(s * x); r += m as i64 }}} r
    }
```

