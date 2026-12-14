---
layout: leetcode-entry
title: "2088. Count Fertile Pyramids in a Land"
permalink: "/leetcode/problem/2026-12-14-2088-count-fertile-pyramids-in-a-land/"
leetcode_ui: true
entry_slug: "2026-12-14-2088-count-fertile-pyramids-in-a-land"
---

[2088. Count Fertile Pyramids in a Land](https://leetcode.com/problems/count-fertile-pyramids-in-a-land/solutions/8646808/kotlin-rust-by-samoylenkodmitry-62qz/) hard
[substack](https://dmitriisamoilenko.substack.com/p/14122026-2088-count-fertile-pyramids?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/EBpUx6PjLAU)

https://dmitrysamoylenko.com/leetcode/

![14.12.2026.webp](/assets/leetcode_daily_images/14.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1572

#### Problem TLDR

Pyramids in 01 matrix

#### Intuition

Three previous cells are heights of the pyramids. Newly created pyramids are min(h1,h2,h3) height max and all in between to 2.

#### Approach

* iterate twice and reverse

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun countPyramids(g: Array<IntArray>) = (0..1).sumOf { g.reverse()
        g.map { it.clone() }.zipWithNext { p, r -> (1..r.size-2).sumOf { c ->
            (r[c]*minOf(p[c-1],p[c],p[c+1])).also { r[c]+=it } } }.sum() }
```
```rust
    pub fn count_pyramids(mut g: Vec<Vec<i32>>) -> i32 {
        let mut s=0; for _ in 0..2 { g.reverse(); cloned(&g).reduce(|p,mut r| {
            for j in 1..r.len()-1 { let v=r[j]*min(&p[j-1..j+2]).unwrap(); r[j]+=v; s+=v } r
        }); } s
    }
```

