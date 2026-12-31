---
layout: leetcode-entry
title: "1791. Find Center of Star Graph"
permalink: "/leetcode/problem/2026-12-31-1791-find-center-of-star-graph/"
leetcode_ui: true
entry_slug: "2026-12-31-1791-find-center-of-star-graph"
---

[1791. Find Center of Star Graph](https://leetcode.com/problems/find-center-of-star-graph/solutions/8669565/kotlin-rust-by-samoylenkodmitry-eqvl/) easy
[substack](https://dmitriisamoilenko.substack.com/p/31122026-1791-find-center-of-star?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/pLCxSFHQCAo)

https://dmitrysamoylenko.com/leetcode/

![31.12.2026.webp](/assets/leetcode_daily_images/31.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1589

#### Problem TLDR

Center of the star-graph

#### Intuition

two first edges share a node

#### Approach

* happy new year

#### Complexity

- Time complexity:
$$O(1)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun findCenter(e: Array<IntArray>)=
    e[0].find{it in e[1]}
```
```rust
    pub fn find_center(e: Vec<Vec<i32>>) -> i32 {
        e[0][e[1].contains(&e[0][1])as usize]
    }
```

