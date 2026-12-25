---
layout: leetcode-entry
title: "672. Bulb Switcher II"
permalink: "/leetcode/problem/2026-12-25-672-bulb-switcher-ii/"
leetcode_ui: true
entry_slug: "2026-12-25-672-bulb-switcher-ii"
---

[672. Bulb Switcher II](https://leetcode.com/problems/bulb-switcher-ii/solutions/8661004/kotlin-rust-by-samoylenkodmitry-uux8/) medium
[substack](https://dmitriisamoilenko.substack.com/p/25122026-672-bulb-switcher-ii?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/jpO35uJ1gKg)

https://dmitrysamoylenko.com/leetcode/

![25.12.2026.webp](/assets/leetcode_daily_images/25.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1583

#### Problem TLDR

Reachable states after pressing exactly P times

#### Intuition

Do not confuse with "any states *before* all presses". This problem asks for exactly P presses and count states only after them.
```
    // 1 1 1 1 1 1 1 1 1 1 1
    // 0 0 0 0 0 0 0 0 0 0 0 b1 from this b2 and b3 are the same
    // 1 0 1 0 1 0 1 0 1 0 1 b2 from this b1,b2,b3 is the same
    // 0 1 0 1 0 1 0 1 0 1 0 b3 from this b1,b2,b3 is the same
    // 0 1 1 0 1 1 0 1 1 0 1 b4 from this b4 is the same

    // b4 ->b1
    // 1 0 0 1 0 0 1 0 0 1 0 b1 from this b1 is the same
    // b4 ->b2
    // 0 0 1 1 1 0 0 0 1 1 1 b2 from this b1 is the same
    // b4 ->b3
    // 1 1 0 0 0 1 1 1 0 0 0 b3 from this b1 is the same
    // b4 ->b4
    // 1 1 1 1 1 1 1 1 1 1 1 b4 from this all is the same

```
* only first 3 bulbs matters
* only 3 presses are not repeating
* simple BFS works

#### Approach

* after BFS is written, we can observe a result and make a lookup for all 8 possible results

#### Complexity

- Time complexity:
$$O(1)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun flipLights(n: Int, p: Int) =
    "0111234247248"[min(3,p)*3+min(3,n)]-'0'
```
```rust
    pub fn flip_lights(n: i32, p: i32) -> i32 {
        (1+n.min(3)*p).min(1<<n.min(3))
    }
```

