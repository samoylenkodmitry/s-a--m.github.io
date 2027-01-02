---
layout: leetcode-entry
title: "1796. Second Largest Digit in a String"
permalink: "/leetcode/problem/2027-01-02-1796-second-largest-digit-in-a-string/"
leetcode_ui: true
entry_slug: "2027-01-02-1796-second-largest-digit-in-a-string"
---

[1796. Second Largest Digit in a String](https://leetcode.com/problems/second-largest-digit-in-a-string/solutions/8672106/kotlin-rust-by-samoylenkodmitry-vja2/) easy
[substack](https://dmitriisamoilenko.substack.com/p/02012027-1796-second-largest-digit?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/3LpzS6m500w)

https://dmitrysamoylenko.com/leetcode/

![02.01.2027.webp](/assets/leetcode_daily_images/02.01.2027.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1592

#### Problem TLDR

Second largest digit

#### Intuition

Filter by 9..0 digit in string or filter+sort.

#### Approach

* use string as digits source + pad to avoid getOrNull

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun secondHighest(s: String)=
    "9876543210//".filter{it in s+"/"}[1]-'0'
```
```rust
    pub fn second_highest(s: String) -> i32 {
       rev(0..10).filter(|d|s.contains(&d.to_string())).nth(1).unwrap_or(-1)
    }
```

