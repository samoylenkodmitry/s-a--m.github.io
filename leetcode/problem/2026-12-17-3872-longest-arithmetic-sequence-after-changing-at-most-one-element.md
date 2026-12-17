---
layout: leetcode-entry
title: "3872. Longest Arithmetic Sequence After Changing At Most One Element"
permalink: "/leetcode/problem/2026-12-17-3872-longest-arithmetic-sequence-after-changing-at-most-one-element/"
leetcode_ui: true
entry_slug: "2026-12-17-3872-longest-arithmetic-sequence-after-changing-at-most-one-element"
---

[3872. Longest Arithmetic Sequence After Changing At Most One Element](https://leetcode.com/problems/longest-arithmetic-sequence-after-changing-at-most-one-element/solutions/8651402/kotlin-rust-by-samoylenkodmitry-7t2d/) medium
[substack](https://dmitriisamoilenko.substack.com/p/17122026-3872-longest-arithmetic?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/9UL_jVCT_pA)

https://dmitrysamoylenko.com/leetcode/

![17.12.2026.webp](/assets/leetcode_daily_images/17.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1575

#### Problem TLDR

Max equal diff subarray after one change

#### Intuition

Use hint: make prefix and suffix on non decreasing lengths. Iterate and combine them and +1.

#### Approach

* spend 1 hr to debug

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun longestArithmetic(n: IntArray) = n.run {
        val R = IntArray(size+1){min(2,size-it)}; var L = 0
        for (i in size-3 downTo 0) if (n[i+1]-n[i]==n[i+2]-n[i+1]) R[i] = R[i+1]+1
        1 + indices.maxOf { i ->
            val s = if (i in 1..<lastIndex) n[i+1]-n[i-1] else null
            val l = if (i>1 && 2*(n[i-1]-n[i-2])==s) L else 1
            val r = if (i<size-2 && 2*(n[i+2]-n[i+1])==s) R[i+1] else 1
            maxOf(L, R[i+1], l+r).also { L = if (i<2 || n[i]-n[i-1]==n[i-1]-n[i-2]) L+1 else 2 }
        }
    }
```
```rust
    pub fn longest_arithmetic(n: Vec<i32>) -> i32 {
        let (mut h, mut h1, mut h2, mut o) = (2, 1, 0, 2);
        (2..n.len()).map(|i| {
            let d = n[i]-n[i-1]; let s = d == n[i-1]-n[i-2];
            o = if s { o+1 } else if i>2 && n[i-1]-n[i-3] == 2*d { if i>3 && n[i-3]-n[i-4] == d { h2+3 } else { 4 } } else { 3 };
            let r = (h+1).max(o).max(if i>2 && n[i]-n[i-2] == 2*(n[i-2]-n[i-3]) { h1+2 } else { 0 });
            (h2, h1, h) = (h1, h, if s { h+1 } else { 2 });
            r
        }).max().unwrap()
    }
```

