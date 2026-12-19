---
layout: leetcode-entry
title: "1961. Check If String Is a Prefix of Array"
permalink: "/leetcode/problem/2026-12-19-1961-check-if-string-is-a-prefix-of-array/"
leetcode_ui: true
entry_slug: "2026-12-19-1961-check-if-string-is-a-prefix-of-array"
---

[1961. Check If String Is a Prefix of Array](https://leetcode.com/problems/check-if-string-is-a-prefix-of-array/solutions/8653522/kotlin-rust-by-samoylenkodmitry-eerr/) easy
[substack](https://dmitriisamoilenko.substack.com/p/19122026-1961-check-if-string-is?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/vH9FtgZJ0Fw)

https://dmitrysamoylenko.com/leetcode/

![19.12.2026.webp](/assets/leetcode_daily_images/19.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1577

#### Problem TLDR

Can s be constructed from prefix concatenation

#### Intuition

Check is s equal to any prefix concatenation. The boring solutoin can be done with pointers.

#### Approach

* Kotlin: scan
* Rust: itertools::any, concat()

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun isPrefixString(s: String, w: Array<String>) =
    s in w.scan("", String::plus)
```
```rust
    pub fn is_prefix_string(s: String, w: Vec<String>) -> bool {
        any(1..=w.len(),|i|w[..i].concat()==s)
    }
```

