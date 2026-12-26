---
layout: leetcode-entry
title: "3842. Toggle Light Bulbs"
permalink: "/leetcode/problem/2026-12-26-3842-toggle-light-bulbs/"
leetcode_ui: true
entry_slug: "2026-12-26-3842-toggle-light-bulbs"
---

[3842. Toggle Light Bulbs](https://leetcode.com/problems/toggle-light-bulbs/solutions/8662246/kotlin-rust-by-samoylenkodmitry-eoym/) easy
[substack](https://dmitriisamoilenko.substack.com/p/26122026-3842-toggle-light-bulbs?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/--J6QxlbcDo)

https://dmitrysamoylenko.com/leetcode/

![26.12.2026.webp](/assets/leetcode_daily_images/26.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1584

#### Problem TLDR

ON bulbs after toggling the given ids

#### Intuition

Brute-force

#### Approach

* Rust: fold can be invoked on &b with Itertools

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun toggleLightBulbs(b: List<*>)=
    (1..100).filter{x->b.count{it==x}%2>0}
```
```rust
    pub fn toggle_light_bulbs(b: Vec<i32>) -> Vec<i32> {
        (1..101).filter(|x|fold(&b,1<0,|a,y|a^(y==x))).collect()
    }
```

