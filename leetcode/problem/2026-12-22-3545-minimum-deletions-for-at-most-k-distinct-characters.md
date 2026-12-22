---
layout: leetcode-entry
title: "3545. Minimum Deletions for At Most K Distinct Characters"
permalink: "/leetcode/problem/2026-12-22-3545-minimum-deletions-for-at-most-k-distinct-characters/"
leetcode_ui: true
entry_slug: "2026-12-22-3545-minimum-deletions-for-at-most-k-distinct-characters"
---

[3545. Minimum Deletions for At Most K Distinct Characters](https://leetcode.com/problems/minimum-deletions-for-at-most-k-distinct-characters/solutions/8657174/kotlin-rust-by-samoylenkodmitry-mzkd/) easy
[substack](https://dmitriisamoilenko.substack.com/p/22122026-3545-minimum-deletions-for?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/uoNnWhMNLuI)

https://dmitrysamoylenko.com/leetcode/

![22.12.2026.webp](/assets/leetcode_daily_images/22.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1580

#### Problem TLDR

Min removals to make at most k uniq in s

#### Intuition

Sort by frequencies and remove the least

#### Approach

* Kotlin: groupBy
* Rust: k_largest

#### Complexity

- Time complexity:
$$O(nlogn)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun minDeletion(s: String, k: Int)=
    -s.groupBy{it}.map{-it.value.size}.sorted().drop(k).sum()
```
```rust
    pub fn min_deletion(s: String, k: i32) -> i32 {
        (s.len()-usize::sum(s.bytes().counts().values().k_largest(k as _)))as _
    }
```

