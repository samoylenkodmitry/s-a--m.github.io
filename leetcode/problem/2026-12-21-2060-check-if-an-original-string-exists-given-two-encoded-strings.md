---
layout: leetcode-entry
title: "2060. Check if an Original String Exists Given Two Encoded Strings"
permalink: "/leetcode/problem/2026-12-21-2060-check-if-an-original-string-exists-given-two-encoded-strings/"
leetcode_ui: true
entry_slug: "2026-12-21-2060-check-if-an-original-string-exists-given-two-encoded-strings"
---

[2060. Check if an Original String Exists Given Two Encoded Strings](https://leetcode.com/problems/check-if-an-original-string-exists-given-two-encoded-strings/solutions/8656022/kotlin-rust-by-samoylenkodmitry-uwbn/) hard
[substack](https://dmitriisamoilenko.substack.com/p/21122026-2060-check-if-an-original?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/pO7Hm71RKnQ)

https://dmitrysamoylenko.com/leetcode/

![21.12.2026.webp](/assets/leetcode_daily_images/21.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1579

#### Problem TLDR

Are patterns matching

#### Intuition

DFS dp of two pointers and two skip counts. Skip the common expanded length of the wildcrads. Enumerate the possible skipping lengths, subtract previous skip arg.

#### Approach

* use the symmetry of the problem ot call reverse (b,a) for strings
* trim the strings gives O(n^3), maintaining the pointers gives O(n^2), 999 is contant
* always consider k>0

#### Complexity

- Time complexity:
$$O(n^3)$$

- Space complexity:
$$O(n^3)$$

#### Code

```kotlin
    val seen = HashSet<String>()
    fun possiblyEquals(a: String, b: String, k: Int = 0): Boolean = when {
        k < 0 -> possiblyEquals(b, a, -k)
        b == "" -> a == "" && k == 0
        a == "" && k == 0 || !seen.add("$a $b $k") -> false
        b[0] < 'a' -> (1..b.takeWhile{it < 'a'}.length).any{possiblyEquals(a, b.drop(it), k - b.take(it).toInt())}
        k > 0 -> possiblyEquals(a, b.drop(1), k - 1)
        a[0] < 'a' -> possiblyEquals(b, a)
        else -> a[0] == b[0] && possiblyEquals(a.drop(1), b.drop(1))
    }
```
```rust
    pub fn possibly_equals(a: String, b: String) -> bool {
        fn f(a: &str, b: &str, k: i32, s: &mut HashSet<String>) -> bool {
            s.insert(format!("{a} {b} {k}")) && match (a.as_bytes(), b.as_bytes(), k) {
                (_, _, ..=-1) | ([..97, ..], [97..=255, ..], 0) => f(b, a, -k, s),
                (_, [], _) => a == "" && k == 0,
                ([], _, 0) => false,
                (_, [..97, ..], _) => (1..=b.len())
                    .any(|i| b[..i].parse().is_ok_and(|n: i32| f(a, &b[i..], k - n, s))),
                (_, _, 1..) => f(a, &b[1..], k - 1, s),
                ([x, ..], [y, ..], _) => x == y && f(&a[1..], &b[1..], 0, s),
            }
        }
        f(&a, &b, 0, &mut HashSet::new())
    }
```

