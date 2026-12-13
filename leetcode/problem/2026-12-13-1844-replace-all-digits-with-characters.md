---
layout: leetcode-entry
title: "1844. Replace All Digits with Characters"
permalink: "/leetcode/problem/2026-12-13-1844-replace-all-digits-with-characters/"
leetcode_ui: true
entry_slug: "2026-12-13-1844-replace-all-digits-with-characters"
---

[1844. Replace All Digits with Characters](https://leetcode.com/problems/replace-all-digits-with-characters/solutions/8645600/kotlin-rust-by-samoylenkodmitry-6oyh/) easy
[substack](https://dmitriisamoilenko.substack.com/p/13122026-1844-replace-all-digits?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/iNC5vRf3nSU)

https://dmitrysamoylenko.com/leetcode/

![13.12.2026.webp](/assets/leetcode_daily_images/13.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1571

#### Problem TLDR

Convert string

#### Intuition

Do the simulation

#### Approach

* in fold we can just ask for the last char

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun replaceDigits(s: String)=
    s.fold(""){a,c->a+if(c<'a')a.last()+(c-'0')else c}
```
```rust
    pub fn replace_digits(mut s: String) -> String {
        let mut p=0;s.bytes().map(|b|if b<60{p+b-48}else{p=b;b}as char).collect()
    }
```

