---
layout: leetcode-entry
title: "1992. Find All Groups of Farmland"
permalink: "/leetcode/problem/2026-12-15-1992-find-all-groups-of-farmland/"
leetcode_ui: true
entry_slug: "2026-12-15-1992-find-all-groups-of-farmland"
---

[1992. Find All Groups of Farmland](https://leetcode.com/problems/find-all-groups-of-farmland/solutions/8648294/kotlin-rust-by-samoylenkodmitry-cohm/) medium
[substack](https://dmitriisamoilenko.substack.com/p/15122026-1992-find-all-groups-of?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/cMejOWnUqMY)

https://dmitrysamoylenko.com/leetcode/

![15.12.2026.webp](/assets/leetcode_daily_images/15.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1573

#### Problem TLDR

1-rects from 1-0 matrix

#### Intuition

Zerofy the cells or just look to the left and to the top.

#### Approach

* Rust: iproduct!

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun findFarmland(l: Array<IntArray>) = l.flatMapIndexed { r, a ->
        a.indices.mapNotNull { c ->
            listOf(r, c,
                l.drop(r).takeWhile { it[c] > 0 }.size + r - 1,
                (a + 0).drop(c).indexOf(0) + c - 1
            ).takeIf { a[c] > 0 && !(r > 0 && l[r-1][c] > 0 || c > 0 && a[c-1] > 0) }
        }
    }
```
```rust
    pub fn find_farmland(l: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
        iproduct!(0..l.len(), 0..l[0].len())
            .filter(|&(r,c)| l[r][c]>0 && !(r>0 && l[r-1][c]>0 || c>0 && l[r][c-1]>0))
            .map(|(r,c)| [r, c,
                r + l[r..].iter().take_while(|a| a[c]>0).count() - 1,
                c + l[r][c..].iter().take_while(|&&x| x>0).count() - 1,
            ].map(|x| x as _).into())
            .collect()
    }
```

