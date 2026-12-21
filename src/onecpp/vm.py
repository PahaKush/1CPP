# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Стековая машина 1C++. При выходе из метода проверяет баланс стеков значений, циклов и обработчиков."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from decimal import Decimal

from . import runtime as rt
from .bytecode import ExpressionCode, MethodInfo, Program, compile_expression
from .lexer import EVALUATE_WORDS, EXECUTE_WORDS
from .platform_data import global_write_error

MAX_DEPTH = 1000


class VMError(Exception):
    """Нарушение модели байт-кода (ошибка компилятора), а не ошибка программы на 1С."""


class Cell:
    __slots__ = ("value",)

    def __init__(self, value=None):
        self.value = value


@dataclass
class PropRef:
    obj: object
    name: str


@dataclass
class IdxRef:
    obj: object
    key: object


@dataclass
class TmpRef:
    index: int


class RefCell(Cell):
    """Передача по ссылке. Изменения параметра сразу видны в свойстве или элементе коллекции."""

    __slots__ = ("ref",)

    def __init__(self, ref: PropRef | IdxRef):
        self.ref = ref  # Cell.__init__ не вызывается: value здесь — свойство, а не слот

    @property
    def value(self):
        r = self.ref
        return rt.get_prop(r.obj, r.name) if isinstance(r, PropRef) else rt.get_index(r.obj, r.key)

    @value.setter
    def value(self, v) -> None:
        r = self.ref
        if isinstance(r, PropRef):
            rt.set_prop(r.obj, r.name, v)
        else:
            rt.set_index(r.obj, r.key, v)


class GlobalCell(Cell):

    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name  # Cell.__init__ не вызывается: значение — свойство глобального контекста, а не слот

    @property
    def value(self):
        obj = rt.GLOBAL_OBJECTS.get(self.name.lower())
        if obj is None:
            raise rt.EmulatorLimit(f"свойства глобального контекста {self.name} в эмуляторе нет — запустите программу "
                                   f"в 1С или в OneScript (--engine oscript)")
        return obj

    @value.setter
    def value(self, v) -> None:
        raise rt.OneCError(global_write_error(self.name))


@dataclass
class Frame:
    method: MethodInfo | None
    cells: list[Cell]
    return_pc: int
    push_result: bool
    stack_base: int
    tmp_base: int
    handler_base: int
    error_base: int = 0
    ret: object = None
    line: int = 0  # последняя LineNum в этом кадре — строка исходника 1C++
    expression: ExpressionCode | None = None
    promise: rt.Promise | None = None


@dataclass
class Handler:
    addr: int
    frames: int
    stack: int
    tmp: int
    errors: int  # глубина стека ошибок на входе в Попытка


@dataclass
class Continuation:
    """Кадр после Ждать. Позиции обработчиков и временных ячеек отсчитываются от начала кадра."""
    frame: Frame
    pc: int
    awaited: object
    stack: list
    tmp: list
    handlers: list[Handler]
    errors: list[rt.ErrorInfo]


def to_vm(v):
    """Преобразует аргумент Python в значение эмулятора."""
    if isinstance(v, str):
        return rt.to_utf16(v)
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        # Нижняя граница числа цифр по длине в битах. Отсекаем большие int до перевода в Decimal.
        digits = max(0, v.bit_length() - 1) * 30102 // 100000 + 1
        rt.check_decimal_digits(digits, "Целый аргумент Python")
        return rt.bounded_decimal(Decimal(v), "Целый аргумент Python")
    if isinstance(v, (float, Decimal)):
        number = v if isinstance(v, Decimal) else Decimal(str(v))
        if not number.is_finite():
            raise ValueError(f"в 1С нет числа {v}: бесконечность и NaN аргументом не передать")
        return rt.bounded_decimal(number, "Числовой аргумент Python")
    if isinstance(v, (list, tuple)):
        return rt.Array([to_vm(x) for x in v])
    return v


class VM:
    def __init__(self, program: Program, max_steps: int | None = 2_000_000, *, env: rt.RuntimeEnv | None = None):
        """max_steps ограничивает число операций. None снимает ограничение."""
        self.p = program
        self.env = env if env is not None else rt.RuntimeEnv()
        self.stack: list = []
        self.tmp: list[Cell] = []
        self.frames: list[Frame] = []
        self.handlers: list[Handler] = []
        self.messages: list[str] = []
        # ОписаниеОшибки() возвращает ошибку текущего обработчика. После вложенной
        # Попытки снова видна внешняя ошибка, за пределами обработчиков строка пуста.
        self.errors: list[rt.ErrorInfo] = []
        self.module_cells = [Cell() for _ in program.main_locals]
        self.builtins = rt.make_builtins(self)
        self.argc = 0
        self.steps = 0
        self.max_steps = max_steps
        self._step_cap = max_steps if max_steps is not None else math.inf
        self._last_expression: tuple[MethodInfo | None, str, bool, ExpressionCode] | None = None
        self._ready: deque[Continuation] = deque()
        self._waiting: list[Continuation] = []

    @property
    def current_error(self) -> rt.ErrorInfo | None:
        base = self.frames[-1].error_base if self.frames else 0
        return self.errors[-1] if len(self.errors) > base else None

    # ---------- ссылки ----------

    def deref(self, v):
        if isinstance(v, Cell):
            return v.value
        if isinstance(v, PropRef):
            return rt.get_prop(v.obj, v.name)
        if isinstance(v, IdxRef):
            return rt.get_index(v.obj, v.key)
        if isinstance(v, TmpRef):
            return self.tmp[v.index].value
        return v

    def store(self, target, value) -> None:
        if isinstance(target, Cell):
            target.value = value
        elif isinstance(target, PropRef):
            rt.set_prop(target.obj, target.name, value)
        elif isinstance(target, IdxRef):
            rt.set_index(target.obj, target.key, value)
        elif isinstance(target, TmpRef):
            self.tmp[target.index].value = value
        else:
            raise VMError(f"Assign: приемник не является ссылкой ({target!r})")

    def pop(self):
        if not self.stack:
            raise VMError("Чтение из пустого стека")
        return self.stack.pop()

    def popv(self):
        return self.deref(self.pop())

    def pop_args(self) -> list:
        n = self.argc
        self.argc = 0
        if n > len(self.stack):
            raise VMError(f"ArgNum {n}, а на стеке {len(self.stack)} значений")
        args = self.stack[len(self.stack) - n :] if n else []
        del self.stack[len(self.stack) - n :]
        return args

    def const(self, i: int):
        source = self.frames[-1].expression if self.frames else None
        return (source or self.p).constants[i][1]

    # ---------- вызовы ----------

    def param_default(self, pinfo):
        if pinfo.default is not None:
            return self.p.constants[pinfo.default][1]  # и при вызове из Вычислить
        return {"Истина": True, "Ложь": False, "NULL": rt.NULL}.get(pinfo.default_kind)

    def enter(self, m_index: int, args: list, push_result: bool, return_pc: int) -> int:
        m = self.p.methods[m_index]
        if len(self.frames) > MAX_DEPTH:
            raise rt.EmulatorLimit(f"глубина вызовов больше {MAX_DEPTH} ({m.name}) — предел эмулятора: в 1С глубокая "
                                   f"рекурсия кончается «Переполнение стека встроенного языка» на глубине, которая "
                                   f"зависит от стека процесса")
        if len(args) > len(m.params):
            raise VMError(f"{m.name}: аргументов {len(args)}, параметров {len(m.params)}")
        cells: list[Cell] = []
        frame_errors = len(self.errors)
        for i, pinfo in enumerate(m.params):
            if i < len(args) and args[i] is not rt.SKIPPED:
                a = args[i]
                if isinstance(a, Cell) and not (pinfo.by_val or m.is_async):
                    cells.append(a)  # по ссылке: параметр и переменная вызывающего — одна ячейка
                elif isinstance(a, (PropRef, IdxRef)) and not (pinfo.by_val or m.is_async):
                    cells.append(RefCell(a))  # свойство и элемент коллекции — тоже по ссылке, как в 1С
                else:
                    cells.append(Cell(self.deref(a)))
            else:
                # не передан или пропущен (Ф(1, , 3)): значение по умолчанию, без него — Неопределено, как в 1С
                cells.append(Cell(self.param_default(pinfo)))
        cells += [Cell() for _ in range(len(m.locals) - len(m.params))]
        self.frames.append(
            Frame(m, cells, return_pc, push_result, len(self.stack), len(self.tmp), len(self.handlers), frame_errors,
                  promise=rt.Promise() if m.is_async else None)
        )
        return m.entry

    def enter_expression(self, text: str, return_pc: int, *, execute: bool = False) -> int:
        """Отдельный код и стек ошибок, те же ячейки и общий счётчик шагов. Вложение без рекурсии Python."""
        if len(self.frames) > MAX_DEPTH:
            raise rt.EmulatorLimit(f"{'Выполнить' if execute else 'Вычислить'}: глубина вызовов больше {MAX_DEPTH}")
        caller = self.frames[-1]
        # У вложенного фрагмента могут быть другие имена ячеек даже при том же вызывающем методе.
        outer = caller.expression.names if caller.expression else None
        cached = self._last_expression if outer is None else None
        if cached and cached[0] is caller.method and cached[1] == text and cached[2] == execute:
            expression = cached[3]
        else:
            expression = compile_expression(text, self.p, caller.method, absent_functions=self.env.absent_functions,
                                            execute=execute, outer=outer)
            if outer is None:
                self._last_expression = caller.method, text, execute, expression
        cells = caller.cells.copy()
        cells.extend(Cell() for _ in range(len(expression.names) - len(cells)))
        self.frames.append(Frame(caller.method, cells, return_pc, not execute, len(self.stack), len(self.tmp),
                                 len(self.handlers), len(self.errors), line=caller.line, expression=expression))
        return 0

    def call(self, name: str, *args):
        """Вызов метода модуля из Python (после run_main) с проверкой инвариантов.

        Число аргументов проверяется как в вызове из кода (semantic.check_calls): лишний и недостающий
        аргумент — ошибка вызова, как в 1С и OneScript, а не нарушение модели и не молчаливое Неопределено.
        """
        idx = self.p.method_index(name)
        m = self.p.methods[idx]
        if len(args) > len(m.params):
            raise rt.OneCError(f"Слишком много фактических параметров в вызове {m.name}")
        if len(args) < m.required:
            raise rt.OneCError(f"Недостаточно фактических параметров в вызове {m.name}")
        start = (len(self.frames), len(self.stack), len(self.tmp), len(self.handlers), len(self.errors))
        self.stack.extend([Cell(to_vm(a)) for a in args])
        self.argc = len(args)
        start_frames = len(self.frames)
        try:
            pc = self.enter(idx, self.pop_args(), True, -1)
            self.execute(pc, start_frames)
        except (rt.OneCError, rt.EmulatorLimit):
            # Неперехваченная ошибка: убрать кадры и стеки этого вызова — иначе они останутся, и
            # следующий call на той же VM упадёт «После выполнения не пусто»
            frames, stack, tmp, handlers, errors = start
            del self.frames[frames:], self.stack[stack:], self.tmp[tmp:], self.handlers[handlers:], self.errors[errors:]
            self.argc = 0
            raise
        result = self.pop()
        self.check_clean()
        # Python и CLI ждут точку входа. В коде BSL вызов вернул бы само обещание.
        return result.result() if m.is_async and isinstance(result, rt.Promise) else result

    def run_main(self) -> None:
        self.frames.append(Frame(None, self.module_cells, -1, False, 0, 0, 0))
        try:
            self.execute(self.p.main_entry, 0)
        except (rt.OneCError, rt.EmulatorLimit):
            # как в call: ошибка в теле модуля оставляла кадр и стек
            self.frames.clear()
            self.stack.clear()
            self.tmp.clear()
            self.handlers.clear()
            self.errors.clear()
            self.argc = 0
            raise
        self.check_clean()

    def check_clean(self) -> None:
        if self.stack or self.tmp or self.handlers or self.errors or self.argc:
            raise VMError(
                f"После выполнения не пусто: стек {len(self.stack)}, Tmp {len(self.tmp)}, "
                f"обработчиков {len(self.handlers)}, ошибок {len(self.errors)}, ArgNum {self.argc}"
            )

    # ---------- исключения ----------

    def handle(self, err: rt.OneCError, stop_frames: int) -> int:
        """Передаёт ошибку ближайшему обработчику Попытка или пробрасывает выше."""
        boundary = max(stop_frames, self.handlers[-1].frames if self.handlers else 0)
        for i in range(len(self.frames) - 1, boundary - 1, -1):
            frame = self.frames[i]
            if frame.promise is None or not frame.method.is_func:
                continue
            # Внешняя Попытка увидит отказ функции лишь в точке Ждать.
            frame.promise.error = err.info()
            del self.frames[i + 1:]
            del self.stack[frame.stack_base:]
            del self.tmp[frame.tmp_base:]
            del self.errors[frame.error_base:]
            self.argc = 0
            return self.leave(frame)
        if not self.handlers or self.handlers[-1].frames <= stop_frames:
            raise err
        h = self.handlers.pop()
        del self.frames[h.frames :]
        del self.stack[h.stack :]
        del self.tmp[h.tmp :]
        del self.errors[h.errors :]  # обработчики, из которых ошибка вылетела, закончились
        self.argc = 0
        self.errors.append(err.info())
        return h.addr

    # ---------- исполнение ----------

    def suspend(self, frame: Frame, pc: int, value) -> int:
        if frame.promise is None:
            raise VMError("Ждать вне асинхронного метода")
        if len(self._ready) + len(self._waiting) >= MAX_DEPTH:
            raise rt.EmulatorLimit(f"Число ожидающих продолжений больше {MAX_DEPTH}")
        stack = self.stack[frame.stack_base:]
        for i, v in enumerate(stack):
            if isinstance(v, TmpRef):
                stack[i] = TmpRef(v.index - frame.tmp_base)
        handlers = [Handler(h.addr, 1, h.stack - frame.stack_base, h.tmp - frame.tmp_base, h.errors - frame.error_base)
                    for h in self.handlers[frame.handler_base:]]
        task = Continuation(frame, pc, value, stack, self.tmp[frame.tmp_base:], handlers, self.errors[frame.error_base:])
        if isinstance(value, rt.Promise) and value.resolved() is None:
            self._waiting.append(task)
        else:
            self._ready.append(task)
        del self.stack[frame.stack_base:]
        del self.tmp[frame.tmp_base:]
        del self.handlers[frame.handler_base:]
        del self.errors[frame.error_base:]
        self.frames.pop()
        if frame.push_result:
            self.stack.append(frame.promise)
        caller = frame.return_pc
        frame.return_pc, frame.push_result = -1, False
        frame.stack_base = frame.tmp_base = frame.handler_base = frame.error_base = 0
        return caller

    def drain(self) -> None:
        """Простое значение и готовое обещание тоже продолжают работу в следующем обороте очереди."""
        saved = self.stack, self.frames, self.tmp, self.handlers, self.errors
        try:
            while self._ready:
                task = self._ready.popleft()
                awaited = task.awaited
                self.stack, self.frames, self.tmp = task.stack, [task.frame], task.tmp
                self.handlers, self.errors = task.handlers, task.errors
                pc = task.pc
                try:
                    self.stack.append(awaited.result() if isinstance(awaited, rt.Promise) else awaited)
                except rt.OneCError as error:
                    pc = self.handle(error, 0)
                if pc >= 0:
                    self._execute(pc, 0)
                self.check_clean()
        finally:
            self.stack, self.frames, self.tmp, self.handlers, self.errors = saved

    def execute(self, pc: int, stop_frames: int) -> None:
        """Исполняет до выхода из кадра, лежащего на глубине stop_frames."""
        token = rt._environment.set(self.env)
        try:
            self._execute(pc, stop_frames)
            if self._ready:
                self.drain()
            if self._waiting:
                raise rt.EmulatorLimit("Нет готовых продолжений для ожидающих обещаний")
        finally:
            self._ready.clear()
            self._waiting.clear()
            rt._environment.reset(token)

    def _execute(self, pc: int, stop_frames: int) -> None:
        while True:
            self.steps += 1
            if self.steps > self._step_cap:
                # Предел эмулятора, а не нарушение модели (VMError, код 3 у onecpp run): честный цикл
                # в 300 000 итераций — не поломка байт-кода
                raise rt.EmulatorLimit(
                    f"превышен лимит шагов ({self.max_steps}) — похоже на бесконечный цикл",
                    self.frames[-1].line if self.frames else 0,
                )
            ins = (self.frames[-1].expression or self.p).code[pc]
            pc += 1
            try:
                pc = self.step(ins.op, ins.arg, pc)
            except rt.OneCError as err:
                if not err.line and self.frames:
                    err.line = self.frames[-1].line  # строка, где ошибка возникла, — до раскрутки кадров
                pc = self.handle(err, stop_frames)
            except rt.EmulatorLimit as err:
                if not err.line and self.frames:
                    err.line = self.frames[-1].line
                raise  # Попытка его не перехватывает
            except ArithmeticError as err:
                # Переполнение возможно и при обычной арифметике с Decimal, переданным через Python API.
                raise rt.EmulatorLimit(f"число вне пределов эмулятора ({type(err).__name__})",
                                       self.frames[-1].line if self.frames else 0) from None
            except MemoryError:
                raise rt.EmulatorLimit("эмулятору не хватило памяти", self.frames[-1].line if self.frames else 0) from None
            except VMError as err:
                line = self.frames[-1].line if self.frames else 0
                raise VMError(f"{err} (строка {line}, адрес {pc - 1})" if line else f"{err} (адрес {pc - 1})") from None
            if pc < 0 or len(self.frames) <= stop_frames:
                return

    def step(self, op: str, arg, pc: int) -> int:  # noqa: C901 — диспетчер операций
        st = self.stack
        frame = self.frames[-1]
        if op == "LdConst":
            st.append(self.const(arg))
        elif op == "LdVar":
            st.append(frame.cells[arg])
        elif op == "LdModVar":
            st.append(self.module_cells[arg])
        elif op == "LdGlb":
            st.append(GlobalCell(self.const(arg)))
        elif op == "LdTrue":
            st.append(True)
        elif op == "LdFalse":
            st.append(False)
        elif op == "LdUndef":
            st.append(None)
        elif op == "LdSkip":
            st.append(rt.SKIPPED)
        elif op == "LdNull":
            st.append(rt.NULL)
        elif op == "LdProp":
            obj = self.popv()
            name = self.const(arg)
            rt.check_prop(obj, name)
            st.append(PropRef(obj, name))
        elif op == "LdIdx":
            key = self.popv()
            obj = self.popv()
            rt.check_index(obj, key)  # как у LdProp: Ф(М[99]) падает при вызове, М[99] = Ф() — до Ф()
            st.append(IdxRef(obj, key))
        elif op == "Assign":
            value = self.popv()
            self.store(self.pop(), value)
        elif op == "Add":
            b = self.popv()
            st.append(rt.add(self.popv(), b))
        elif op in ("Sub", "Mul", "Div", "Mod"):
            b = self.popv()
            st.append(rt.arith({"Sub": "-", "Mul": "*", "Div": "/", "Mod": "%"}[op], self.popv(), b))
        elif op in ("Cmp", "Neq"):
            b = self.popv()
            eq = rt.equal(self.popv(), b)
            st.append(eq if op == "Cmp" else not eq)
        elif op in ("Lt", "Gt", "Lte", "Gte"):
            b = self.popv()
            st.append(rt.compare({"Lt": "<", "Gt": ">", "Lte": "<=", "Gte": ">="}[op], self.popv(), b))
        elif op == "Neg":
            st.append(rt.negate(self.popv()))
        elif op == "Pos":
            st.append(rt.to_number(self.popv()))
        elif op == "Not":
            st.append(not rt.to_bool(self.popv()))
        elif op == "Jmp":
            return arg
        elif op == "JmpFalse":
            if not rt.to_bool(self.popv()):
                return arg
        elif op == "JmpTrue":
            if rt.to_bool(self.popv()):
                return arg
        elif op == "ArgNum":
            self.argc = arg
        elif op in ("CallLoc", "CallLocF"):
            return self.enter(arg, self.pop_args(), op == "CallLocF", pc)
        elif op in ("CallExport", "CallExportProc"):
            # В Вычислить вызов через точку проверяет метод объекта после вычисления аргументов.
            index, name = arg
            args = self.pop_args()
            if index is None:
                raise rt.OneCError(f"Метод объекта не обнаружен ({name})")
            method = self.p.methods[index]
            if not method.is_func and op == "CallExport":
                raise rt.OneCError(f"Обращение к процедуре объекта как к функции ({name})")
            if len(args) < method.required:
                raise rt.OneCError("Недостаточно фактических параметров")
            if len(args) > len(method.params):
                raise rt.OneCError("Слишком много фактических параметров")
            return self.enter(index, args, op == "CallExport", pc)
        elif op in ("CallGlb", "CallGlbF"):
            name = self.const(arg)
            args = [self.deref(a) for a in self.pop_args()]
            if name.lower() in EXECUTE_WORDS:
                if len(args) != 1 or args[0] is rt.SKIPPED or op != "CallGlb":
                    raise rt.EmulatorLimit(f"{name}: ожидается один фрагмент BSL")
                return self.enter_expression(rt.present(args[0]), pc, execute=True)
            if name.lower() in EVALUATE_WORDS:
                if len(args) != 1 or args[0] is rt.SKIPPED or op != "CallGlbF":
                    raise rt.EmulatorLimit(f"{name}: ожидается одно выражение")
                return self.enter_expression(rt.present(args[0]), pc)
            fn = self.builtins.get(name.lower())
            if fn is None:
                # Не ошибка 1С, а предел эмулятора: неизвестную функцию 1С не компилирует, а известную
                # (Формат, ЧислоПрописью…) выполняет — перехватывать это Попытка не должна
                raise rt.EmulatorLimit(f"функции {name} в эмуляторе нет — запустите программу в 1С или в OneScript (--engine oscript)")
            args = rt.fill_skipped(name, fn, args)
            rt.check_arity(name, fn, args)
            result = fn(*args)
            if isinstance(result, str):  # СтрЗаменить(С, "а", "аа") в цикле растёт, как и сцепка
                rt.check_length(len(result), f"результат {name}")
            if op == "CallGlbF":
                st.append(result)
        elif op in ("CallProc", "CallFunc"):
            raw = self.pop_args()
            obj = self.popv()
            name = self.const(arg)
            out = (len(raw) == 2 and (isinstance(obj, rt.Structure) or getattr(obj, "PROPERTY_OUT", False))
                   and rt.METHOD_ALIASES.get(name.lower(), name.lower()) == "свойство")
            keep = getattr(obj, "KEEPS_SKIPPED", False)  # тип различает пропуск и Неопределено (СписокЗначений)
            args = [(a if keep else None) if a is rt.SKIPPED or out and k == 1 else self.deref(a)
                    for k, a in enumerate(raw)]
            result = rt.call_method(obj, name, args, as_func=(op == "CallFunc"))
            if isinstance(result, str):
                rt.check_length(len(result), f"результат .{name}()")
            if out and isinstance(raw[1], (Cell, PropRef, IdxRef)):
                # Свойство(Ключ, НайденноеЗначение): второй параметр — по ссылке
                self.store(raw[1], rt.get_prop(obj, rt.present(args[0]).strip()) if result else None)
            if op == "CallFunc":
                st.append(result)
        elif op == "MakeArray":
            st.append(rt.Array(self.deref(a) for a in self.pop_args()))
        elif op == "New":
            args = [None if a is rt.SKIPPED else self.deref(a) for a in self.pop_args()]  # Структура("а,б", , 2)
            st.append(rt.new_object(self.const(arg), args))
        elif op == "PutTmp":
            if len(self.tmp) - frame.tmp_base != arg:
                raise VMError(f"PutTmp {arg}: глубина Tmp в кадре {len(self.tmp) - frame.tmp_base}")
            self.tmp.append(Cell())
        elif op == "LdTmp":
            st.append(TmpRef(frame.tmp_base + arg))
        elif op == "PopTmp":
            if len(self.tmp) - frame.tmp_base < arg:
                raise VMError(f"PopTmp {arg}: в кадре только {len(self.tmp) - frame.tmp_base}")
            del self.tmp[len(self.tmp) - arg :]
        elif op == "Iter":
            st.append(rt.iterate(self.popv()))
        elif op == "Next":
            ref = self.pop()
            it = self.deref(ref)
            if not isinstance(it, rt.Iterator):
                raise VMError("Next: в переменной не итератор")
            if it.pos < len(it.items):
                self.store(ref, it.items[it.pos])
                it.pos += 1
                st.append(True)
            else:
                st.append(False)
        elif op == "Ret":
            frame.ret = self.popv()
        elif op == "Await":
            return self.suspend(frame, pc, self.popv())
        elif op == "LineNum":
            frame.line = arg
        elif op == "BlckEnd":
            pass
        elif op == "End":
            return self.leave(frame)
        elif op == "Try":
            self.handlers.append(Handler(arg, len(self.frames), len(st), len(self.tmp), len(self.errors)))
        elif op == "EndTry":
            if len(self.handlers) <= frame.handler_base:
                raise VMError("EndTry без открытой Попытка в этом кадре")
            self.handlers.pop()
        elif op == "EndCatch":
            if len(self.errors) <= frame.error_base:
                raise VMError("EndCatch вне обработчика Исключение в этом кадре")
            self.errors.pop()
        elif op == "Raise":
            # arg — число аргументов формы ВызватьИсключение(Текст, Категория, …) (0 — ВызватьИсключение Текст)
            values = [None if v is rt.SKIPPED else self.deref(v) for v in reversed([self.pop() for _ in range(max(arg, 1))])]
            rt.raise_args(values)
            code = rt.present(values[2]) if len(values) > 2 else ""
            details = rt.present(values[3]) if len(values) > 3 else ""
            cause = values[4] if len(values) > 4 else None
            raise rt.OneCError(rt.present(values[0]), code=code, details=details,
                               cause=replace(cause) if cause is not None else None)
        elif op == "Pop":
            self.pop()
        elif op == "Limit":
            raise rt.EmulatorLimit(f"{self.const(arg)} — в эмуляторе нет: запустите программу в 1С или в OneScript")
        elif op == "NewDyn":
            args = [None if a is rt.SKIPPED else self.deref(a) for a in self.pop_args()]
            kind = args[0]
            name = kind.name if isinstance(kind, rt.TypeValue) else rt.present(kind)
            params = args[1] if len(args) > 1 else None
            array_params = isinstance(params, rt.Array) or getattr(params, "ARRAY_ITEMS", False)
            st.append(rt.new_object(name, list(params.items) if array_params else [], dynamic=True))
        elif op == "ReRaise":
            if self.current_error is None:
                raise VMError("ReRaise вне обработчика Исключение")
            # Та же ошибка с той же строкой, а не строка ВызватьИсключение;.
            raise self.current_error.error()
        else:
            raise VMError(f"Неизвестная операция {op}")
        return pc

    def leave(self, frame: Frame) -> int:
        name = frame.method.name if frame.method else "тела модуля"
        if len(self.stack) != frame.stack_base:
            raise VMError(f"Нарушен баланс стека при выходе из {name}: {len(self.stack) - frame.stack_base:+d}")
        if len(self.tmp) != frame.tmp_base:
            raise VMError(f"Утечка временных переменных Tmp при выходе из {name}: {len(self.tmp) - frame.tmp_base}")
        if len(self.handlers) != frame.handler_base:
            raise VMError(f"Незакрытая Попытка при выходе из {name}")
        if len(self.errors) != frame.error_base:
            raise VMError(f"Незакрытый обработчик Исключение при выходе из {name}")
        self.frames.pop()
        if frame.promise is not None:
            frame.promise.value = frame.ret
            frame.promise.done = True
            frame.ret = frame.promise
            if self._waiting:
                waiting, self._waiting = self._waiting, []
                for task in waiting:
                    if task.awaited.resolved() is None:
                        self._waiting.append(task)
                    else:
                        self._ready.append(task)
        if frame.push_result:
            self.stack.append(frame.ret)
        return frame.return_pc


def run(program: Program, entry: str | None = None, *args):
    """Выполнить тело модуля, затем (если задано) метод entry; вернуть (результат, vm)."""
    vm = VM(program)
    vm.run_main()
    result = vm.call(entry, *args) if entry else None
    return result, vm
