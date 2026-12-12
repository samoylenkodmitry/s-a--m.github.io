---
layout: leetcode-entry
title: "3732. Maximum Product of Three Elements After One Replacement"
permalink: "/leetcode/problem/2026-12-12-3732-maximum-product-of-three-elements-after-one-replacement/"
leetcode_ui: true
entry_slug: "2026-12-12-3732-maximum-product-of-three-elements-after-one-replacement"
---

[3732. Maximum Product of Three Elements After One Replacement](https://leetcode.com/problems/maximum-product-of-three-elements-after-one-replacement/solutions/8644124/kotlin-rust-by-samoylenkodmitry-avtl/) medium
[substack](https://dmitriisamoilenko.substack.com/p/12122026-3732-maximum-product-of?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/Pr0yrtOKfBY)

https://dmitrysamoylenko.com/leetcode/

![12.12.2026.webp](/assets/leetcode_daily_images/12.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1570

#### Problem TLDR

Max product of 3 numbers after replacing one to anything

#### Intuition

We only picking the two numbers. Their product can be negative or positive. The final sign is mitigated by the replacement number.

#### Approach

* sort or k_largest

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun maxProduct(n: IntArray)=
    n.sortedBy{-abs(it)}.let{abs(100000L*it[0]*it[1])}
```
```rust
    pub fn max_product(n: Vec<i32>) -> i64 {
        n.iter().map(|x|x.abs()as i64).k_largest(2).fold(100000,Mul::mul)
    }
```

