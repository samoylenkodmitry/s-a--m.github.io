---
layout: leetcode-entry
title: "319. Bulb Switcher"
permalink: "/leetcode/problem/2026-12-24-319-bulb-switcher/"
leetcode_ui: true
entry_slug: "2026-12-24-319-bulb-switcher"
---

[319. Bulb Switcher](https://leetcode.com/problems/bulb-switcher/solutions/8659932/kotlin-rust-by-samoylenkodmitry-rqek/) medium
[substack](https://dmitriisamoilenko.substack.com/p/24122026-319-bulb-switcher?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/pFqpFCy0ixg)

https://dmitrysamoylenko.com/leetcode/

![24.12.2026.webp](/assets/leetcode_daily_images/24.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1582

#### Problem TLDR

Turned ON bulbs after toggling n rounds every i-th

#### Intuition

```j
    // 0000000000000000 0
    // 1111111111111111 1
    // 1010101010101010 2
    // 1000000000000000 3
    // 1001000100010001 4
    // 1001100101010011 5
    // 1001110101000011 6
    // 1001111101000111 7
    // 1001111001000110 8
    // 1001111011000110 9
    // 1001111010000110 10
    // 1001111010100110 11 each bit flipped by divisors, 10 by 5 and 2

```
looked up the discussions
To jump from observation "each bit flipped by divisors, 10 by 5 and 2" to the sqrt, we have to "invent and proove" the fact that every divisor has a pair: for M divisors are k and M/k.
From that follows, the only divisor witout pair is k==M/k or k^2=M
Then solution is (1..n).count{it*it <=n} or (1..sqrt(n)).count{true} or sqrt(n)

#### Approach

* quake3 sqrt: float representation is a base and exp part, meaning we can operate on log space where log(x^2)=2*log(x) and so on; and we can do several steps of Newton interpolation

#### Complexity

- Time complexity:
$$O(log(n))$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun bulbSwitch(n: Int)=Math.sqrt(1.0*n).toInt()
```
```rust
    pub fn bulb_switch(n: i32) -> i32 {
        let x = n as f64; //.quake3 fact float numbers ~ log in the memory, log(X^2) = 2logX
        let mut y = f64::from_bits(0x5fe6eb50c7b537a9 - (x.to_bits() >> 1)); // what the ***k?
        y *= 1.5 - 0.5 * x * y * y; // 1st iteration
        y *= 1.5 - 0.5 * x * y * y; // 2nd iteration, this can be removed (no it can't)
        y *= 1.5 - 0.5 * x * y * y; // 3rd iteration, good enough for i32
        (x * y + 5e-6) as _
    }
```

