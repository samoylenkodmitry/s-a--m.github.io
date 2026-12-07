---
layout: leetcode-entry
title: "2086. Minimum Number of Food Buckets to Feed the Hamsters"
permalink: "/leetcode/problem/2026-12-07-2086-minimum-number-of-food-buckets-to-feed-the-hamsters/"
leetcode_ui: true
entry_slug: "2026-12-07-2086-minimum-number-of-food-buckets-to-feed-the-hamsters"
---

[2086. Minimum Number of Food Buckets to Feed the Hamsters](https://leetcode.com/problems/minimum-number-of-food-buckets-to-feed-the-hamsters/solutions/8637503/kotlin-rust-by-samoylenkodmitry-4s8r/) medium
[substack](https://dmitriisamoilenko.substack.com/p/07122026-2086-minimum-number-of-food?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/8Ny4DijyNKQ)

https://dmitrysamoylenko.com/leetcode/

![07.12.2026.webp](/assets/leetcode_daily_images/07.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1565

#### Problem TLDR

Feed H with dots, H.H shared

#### Intuition

Two cases:
1) H.H shares the dot, find all of them and do +1
2) everything else is +1 for each of the H

Corner cases are HH., .HH and H

#### Approach

* Kotlin can split by multiple arguments

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun minimumBuckets(h: String) =
    if ("HHH" in "H${h}H") -1 else h.split("H.H", "H").size - 1
```
```rust
    pub fn minimum_buckets(h: String) -> i32 {
        if format!("H{h}H").contains("HHH") { -1 } else { h.replace("H.H", "H").matches('H').count() as _ }
    }
```

