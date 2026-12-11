// Root build: plugin versions only. Modules apply what they need.
//  :core  pure Kotlin/JVM (org.jetbrains.kotlin.jvm), unit-tested with JUnit on the desktop JVM
//  :app   Android application (AGP 9 built-in Kotlin + Compose compiler plugin)
plugins {
    id("com.android.application") version "9.5.3" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.5.0" apply false
    id("org.jetbrains.kotlin.jvm") version "2.5.0" apply false
}
