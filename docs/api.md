# Python API

[Руководство](../README.md#guide) · [Предыдущая глава](vm.md) · [Следующая глава](cli.md)

<a name="library"></a>

## Получить BSL из строки

```python
from pathlib import Path

from onecpp import transpile

source = 'Итог = 10; Итог += 5; Сообщить(Итог);'
bsl = transpile(source)
print(bsl)
Path("result.bsl").write_text(bsl, encoding="utf-8-sig")
```

`transpile` возвращает текст BSL. В примере один и тот же результат выводится
на экран и записывается в файл для Конфигуратора.

## Проверить и выполнить один модуль

Этот пример использует `price.1cpp` из [раздела о компиляции](language.md#compile). Дерево разбирается
и подготавливается один раз. Подготовленный модуль можно передать анализатору,
транслятору и генератору байт-кода.

```python
from pathlib import Path

from onecpp import CompileError, parse
from onecpp.bytecode import compile_program
from onecpp.lint import lint, platform_rules
from onecpp.runtime import EmulatorLimit, OneCError, serialize
from onecpp.semantic import prepare
from onecpp.vm import VM

source = Path("price.1cpp").read_text(encoding="utf-8-sig")
try:
    module = prepare(parse(source))
    issues = lint(module) + platform_rules(module, source, context="server")
    for item in issues:
        print(item.line, item.col, item.code, item.message)

    if not issues:
        vm = VM(compile_program(module), max_steps=10_000)
        vm.run_main()
        result = vm.deref(vm.call("КОплате", 120, 3, 10))
        for message in vm.messages:
            print(message)
        print(serialize(result))  # 324
except CompileError as exc:
    print(exc.line, exc.col, exc.message)
except (OneCError, EmulatorLimit) as exc:
    print(exc.line, exc.message)
```

`lint` проверяет сам код 1C++. `platform_rules` добавляет сообщения
по сгенерированному BSL с позициями в исходнике. `vm.run_main()` инициализирует
модуль. Повторные вызовы `vm.call(...)` на том же экземпляре сохраняют состояние
модуля и общий счётчик шагов. У конструктора `VM` лимит по умолчанию составляет
2 000 000 операций. Для снятия лимита передайте `max_steps=None`.

`VM.call`, `dispatch`, `resolve` и результаты внешних методов принимают
`None`, `bool`, `str`, `int`, конечные `float` и `Decimal`, а также `datetime`
без часового пояса с точностью до секунды. Объекты ВМ сохраняют идентичность.
Вложенные списки и кортежи становятся массивами. Если один список передан
дважды в одном вызове, оба аргумента видят один и тот же массив. Изменения
массива не меняют исходный список. Каждое вхождение кортежа создаёт свой массив.

Цикл в списке, дата с поясом или долями секунды и неподдерживаемые типы
(например, `dict` и `bytes`) вызывают `ValueError` в Python. Превышение
лимита обхода коллекций или длины отдельной строки вызывает `EmulatorLimit`.
Каждая строка, включая вложенные значения и внешние ответы, проверяется
до преобразования. Предел составляет 50 000 000 единиц UTF-16. Например,
`"📦"` занимает две единицы. Если `resolve` отклонил значение, обещание
остаётся открытым и можно передать исправленный ответ.

Язык `НСтр` по умолчанию — `ru`. Для конкретного экземпляра можно задать другой
язык и перечислить имена типов, отсутствие которых вы проверили в целевой базе.

```python
from onecpp.runtime import RuntimeEnv

env = RuntimeEnv(language="en", absent_types=frozenset({"НетТакогоТипа"}),
                 absent_functions=frozenset({"НетМетода"}))
vm = VM(compile_program(module), env=env)
vm.run_main()
```

Для имён из `absent_types` операции `Тип` и `Новый` возвращают управление в `Исключение`, как в базе
без такого типа. Указывайте русское и английское имя по отдельности. Если ВМ
уже знает тип, добавить его в этот список нельзя. Для остальных неизвестных
типов сохраняется `EmulatorLimit`. Настройка не загружает метаданные автоматически.

<a name="events"></a>

## Передать ответ асинхронной функции

Если результат нужен сразу, вызовите `vm.call(...)`. ВМ выполнит готовые
продолжения. Если для завершения нужен ответ извне, `call` выдаст `EmulatorLimit`
и ВМ отклонит запоздалый ответ. Для работы с паузами используйте `dispatch`.

```python
from onecpp.bytecode import compile_program
from onecpp.vm import VM

vm = VM(compile_program("async fn Принять(Ответ) { Возврат 1 + (Ждать Ответ); }"))
vm.run_main()
ответ = vm.promise()
результат = vm.dispatch("Принять", ответ)
готово = vm.drain()
assert not готово
vm.resolve(ответ, 41)
vm.drain(final=True)
assert результат.result() == 42
```

Все операции выполняйте в одном потоке. `dispatch` запускает обработчик до
первого `Ждать` или возврата. `drain()` выполняет готовые продолжения и возвращает
`False`, пока остаются ожидающие методы. Для одного оборота очереди есть
`run_turn()`. Передайте ответ один раз через `resolve` или ошибку `OneCError`
через `reject`. Продолжения запустятся при следующей обработке очереди.
Если в `reject` передан другой тип ошибки, ВМ выдаст `TypeError`,
а обещание останется открытым для ответа.

Вызывайте `drain(final=True)`, когда все внешние ответы получены. Если остались
ожидающие методы, ВМ выдаст `EmulatorLimit`. У функции, которая напрямую вернула
внешнее обещание, очередь может быть пустой до прихода ответа. В этом случае
готовность результата проверяйте через `результат.done`.

## Проверить имена перед генерацией BSL

При работе из Python контекст у `BSLTranspiler` сам по себе не останавливает
генерацию на неизвестном имени. Для поведения `bsl --config` передайте один
контекст в `prepare`, `undefined_error` и транслятор. Функция ниже принимает
каталог с `Configuration.xml` и имя модуля, например `Catalogs.Склады.ObjectModule`.

```python
from pathlib import Path

from onecpp import BSLTranspiler, parse
from onecpp.configuration import module_context, read_configuration
from onecpp.semantic import prepare, undefined_error


def compile_module(source: str, dump: Path, module_name: str) -> str:
    ctx = module_context(read_configuration(dump), module_name)
    prepared = prepare(parse(source), ctx)
    error = undefined_error(prepared.module, ctx)
    if error is not None:
        raise error
    return BSLTranspiler(context=ctx).transpile(prepared)
```

`undefined_error` возвращает `CompileError` с текстом и позицией первой ошибки
или `None`. Чтобы получить список замечаний с кодами `E100` и `E101`,
используйте `onecpp.lint.lint(prepared, context=ctx)`.

## Проверить и перевести BSL

```python
from pathlib import Path

from onecpp.bslcheck import check_file
from onecpp.frombsl import convert

path = Path("legacy.bsl")
for item in check_file(path):
    print(item.line, item.col, item.code, item.message)

result = convert(path.read_text(encoding="utf-8-sig"))
if result.notes.unsupported:
    for line, reason in result.notes.unsupported:
        print(line, reason)
else:
    print(result.code)
```

Для проверки текста в памяти есть `onecpp.bslcheck.check(текст)`.
При ошибке разбора `convert` может вызвать `CompileError`.
Поле `result.notes.inner_comments` содержит число потерянных комментариев
внутри многострочных строк.

В долгоживущем процессе после замены файлов XML-выгрузки вызовите
`onecpp.configuration.clear_configuration_cache()` и заново получите индекс
через `onecpp.configuration.read_configuration(путь)`. При новом запуске
команды из терминала кэш уже пуст.
