---
layout: leetcode-entry
title: "3964. Minimum Lights to Illuminate a Road"
permalink: "/leetcode/problem/2026-12-28-3964-minimum-lights-to-illuminate-a-road/"
leetcode_ui: true
entry_slug: "2026-12-28-3964-minimum-lights-to-illuminate-a-road"
---

[3964. Minimum Lights to Illuminate a Road](https://leetcode.com/problems/minimum-lights-to-illuminate-a-road/solutions/8665309/kotlin-rust-by-samoylenkodmitry-kk40/) medium
[substack](https://dmitriisamoilenko.substack.com/p/28122026-3964-minimum-lights-to-illuminate?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/m6G-Zr8XniQ)

https://dmitrysamoylenko.com/leetcode/

![28.12.2026.webp](/assets/leetcode_daily_images/28.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1586

#### Problem TLDR

Min new bulbs to cover the gaps

#### Intuition

Scan forwards and keep track of max distance lit from the current position. Then scan backwards and do the same but when meet 0 place a new bulb covering current, next and next-next cell.

#### Approach

* scan for both Kotlin & Rust

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun minLights(l: IntArray) =
    l.scan(1) { r, v -> max(r - 1, v + min(1, v)) }.reversed()
     .scan(1) { r, v -> max(v,if (r<1) 2 else r-1)}.count {it<1}
```
```rust
    pub fn min_lights(l: Vec<i32>) -> i32 {
        rev(l.iter().scan(0, |r, &v| { *r = (*r - 1).max(v + v.min(1)); Some(*r) }).collect_vec())
        .scan(0, |r, v| { *r = v.max(*r - 1); Some(if *r < 1 { *r = 3; 1 } else { 0 }) }).sum()
    }
```

